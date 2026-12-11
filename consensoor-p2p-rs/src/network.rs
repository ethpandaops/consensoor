//! Tokio-driven libp2p host that consensoor drives from Python.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use async_channel::{bounded, Receiver, Sender};
use enr::{CombinedKey, Enr};
use futures::StreamExt;
use libp2p::{
    core::{muxing::StreamMuxerBox, upgrade, ConnectedPoint},
    gossipsub::{self, IdentTopic, ValidationMode},
    identify, identity, noise,
    request_response,
    swarm::{NetworkBehaviour, SwarmEvent},
    tcp, yamux, Multiaddr, Swarm, Transport,
};
use parking_lot::Mutex;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use tokio::runtime::Runtime;

use crate::blocks_by_range::{
    self, BlocksByRangeBehaviour, BlocksByRangeEvent, BlocksByRangeRequest, BlocksByRangeResponse,
};
use crate::raw_rpc::{self, RawRpcBehaviour, RawRpcEvent, RawRpcRequest, RawRpcResponse};
use crate::blocks_by_root::{
    self, BlocksByRootBehaviour, BlocksByRootEvent, BlocksByRootRequest, BlocksByRootResponse,
};
use crate::bootnode;
use crate::gossip;
use crate::rpc::{
    self, GoodbyeEvent, GoodbyeMessage, MetaDataMessage, MetaDataRequest, MetadataEvent,
    PingEvent, PingMessage, StatusEvent, StatusMessage,
};

const ETH2_AGENT_VERSION: &str = "consensoor/0.1.0";

/// Per-peer ring buffer cap for `downscore_reasons` (PR #606). 16 entries
/// is enough to surface the last few minutes of score-affecting events
/// for a misbehaving peer without unbounded memory growth.
const PEER_DOWNSCORE_REASONS_CAP: usize = 16;

/// Bounds on the `score` field surfaced via `/eth/v1/node/peers`
/// (PR #606). Matches lighthouse/lodestar/grandine's `[-100, +100]`
/// range — every score-write path clamps so the API never reports
/// out-of-range numbers, no matter how many events accumulate.
const PEER_SCORE_MIN: f64 = -100.0;
const PEER_SCORE_MAX: f64 = 100.0;

// Eth2 P2P spec (consensus-specs phase0/p2p-interface.md) + lighthouse
// reference impl (`lighthouse_network::service::Behaviour`):
//   gossipsub  — REQUIRED
//   identify   — REQUIRED (used to advertise our agent + supported protocols)
//   eth2 Status / Goodbye / Ping / MetaData RPCs  — REQUIRED
//   beacon_blocks_by_range  — REQUIRED
// Notable absence vs. our previous setup: libp2p::ping (`/ipfs/ping/1.0.0`).
// Lighthouse does NOT enable it. The eth2 spec uses the RPC ping at
// /eth2/beacon_chain/req/ping/1/ssz_snappy, which is `eth2_ping` below.
// Keeping libp2p::ping around opens an extra substream every 15s and
// triggers connection close on the first transient failure — that's
// what was killing peers ~60-90s after connect.
#[derive(NetworkBehaviour)]
struct Eth2Behaviour {
    gossipsub: gossipsub::Behaviour,
    identify: identify::Behaviour,
    status: rpc::StatusBehaviour,
    eth2_ping: rpc::PingBehaviour,
    goodbye: rpc::GoodbyeBehaviour,
    metadata: rpc::MetadataBehaviour,
    blocks_by_range: BlocksByRangeBehaviour,
    blocks_by_root: BlocksByRootBehaviour,
    /// Gloas ExecutionPayloadEnvelopesByRoot v1 (SSZ handled in Python).
    envelopes_by_root: RawRpcBehaviour,
    /// Fulu DataColumnSidecarsByRoot v1.
    columns_by_root: RawRpcBehaviour,
    /// Fulu DataColumnSidecarsByRange v1.
    columns_by_range: RawRpcBehaviour,
    /// EIP-7805 InclusionListsByIndices v1.
    inclusion_lists_by_indices: RawRpcBehaviour,
}

#[pyclass]
#[derive(Clone)]
pub struct NetworkConfig {
    #[pyo3(get, set)]
    pub listen_addr: String,
    #[pyo3(get, set)]
    pub external_addr: Option<String>,
    #[pyo3(get, set)]
    pub bootnodes: Vec<String>,
    #[pyo3(get, set)]
    pub fork_digest: Vec<u8>,
    #[pyo3(get, set)]
    pub seed_phrase: Option<String>,
    #[pyo3(get, set)]
    pub max_peers: usize,
    #[pyo3(get, set)]
    pub agent_version: String,
    /// SSZ-encoded `next_fork_version` (4 bytes) for the `eth2` ENR field.
    #[pyo3(get, set)]
    pub next_fork_version: Vec<u8>,
    /// `next_fork_epoch` for the `eth2` ENR field.
    #[pyo3(get, set)]
    pub next_fork_epoch: u64,
    /// SSZ-encoded `attnets` Bitvector[ATTESTATION_SUBNET_COUNT].
    #[pyo3(get, set)]
    pub attnets: Vec<u8>,
    /// SSZ-encoded `syncnets` Bitvector[SYNC_COMMITTEE_SUBNET_COUNT].
    #[pyo3(get, set)]
    pub syncnets: Vec<u8>,
    /// PeerDAS `custody_group_count` (`cgc` ENR field).
    #[pyo3(get, set)]
    pub cgc: u64,
    /// External IPv4 to advertise in the ENR. None = omit ip field.
    #[pyo3(get, set)]
    pub external_ip: Option<String>,
    /// UDP port for the libp2p QUIC transport (p2p-interface: QUIC is a
    /// MUST-support primary transport). None = tcp_port + 1, mirroring
    /// Lighthouse's default. Must differ from the discv5 UDP port, which
    /// binds tcp_port.
    #[pyo3(get, set)]
    pub quic_port: Option<u16>,
}

#[pymethods]
impl NetworkConfig {
    #[new]
    #[pyo3(signature = (
        listen_addr="/ip4/0.0.0.0/tcp/9000".to_string(),
        external_addr=None,
        bootnodes=Vec::new(),
        fork_digest=Vec::new(),
        seed_phrase=None,
        max_peers=64,
        agent_version=ETH2_AGENT_VERSION.to_string(),
        next_fork_version=vec![0u8; 4],
        next_fork_epoch=u64::MAX,
        attnets=vec![0u8; 8],
        syncnets=vec![0u8; 1],
        cgc=4,
        external_ip=None,
        quic_port=None,
    ))]
    pub fn new(
        listen_addr: String,
        external_addr: Option<String>,
        bootnodes: Vec<String>,
        fork_digest: Vec<u8>,
        seed_phrase: Option<String>,
        max_peers: usize,
        agent_version: String,
        next_fork_version: Vec<u8>,
        next_fork_epoch: u64,
        attnets: Vec<u8>,
        syncnets: Vec<u8>,
        cgc: u64,
        external_ip: Option<String>,
        quic_port: Option<u16>,
    ) -> Self {
        Self {
            listen_addr,
            external_addr,
            bootnodes,
            fork_digest,
            seed_phrase,
            max_peers,
            agent_version,
            next_fork_version,
            next_fork_epoch,
            attnets,
            syncnets,
            cgc,
            external_ip,
            quic_port,
        }
    }
}

/// Extract the `/tcp/<port>` component from a libp2p Multiaddr.
fn parse_tcp_port(addr: &Multiaddr) -> Option<u16> {
    use libp2p::multiaddr::Protocol;
    addr.iter().find_map(|p| match p {
        Protocol::Tcp(port) => Some(port),
        _ => None,
    })
}

/// Dial a peer that may expose several endpoints. Callers pass the
/// addresses QUIC-first (p2p-interface: "clients SHOULD prioritise peer's
/// QUIC addresses"); with `dial_concurrency_factor(1)` the swarm walks the
/// list sequentially, so TCP naturally serves as the fallback when the
/// QUIC endpoint is unreachable.
fn dial_peer(
    swarm: &mut Swarm<Eth2Behaviour>,
    mut addrs: Vec<Multiaddr>,
) -> Result<(), libp2p::swarm::DialError> {
    use libp2p::multiaddr::Protocol;
    use libp2p::swarm::dial_opts::DialOpts;
    match addrs.len() {
        0 => Ok(()),
        1 => swarm.dial(addrs.remove(0)),
        _ => {
            let peer_id = addrs.iter().flat_map(|a| a.iter()).find_map(|p| match p {
                Protocol::P2p(pid) => Some(pid),
                _ => None,
            });
            match peer_id {
                Some(pid) => swarm.dial(DialOpts::peer_id(pid).addresses(addrs).build()),
                None => {
                    // No peer id to group the dial attempts under — fall back
                    // to independent per-address dials (best effort).
                    let mut result = Ok(());
                    for a in addrs {
                        if let Err(e) = swarm.dial(a) {
                            result = Err(e);
                        }
                    }
                    result
                }
            }
        }
    }
}

/// Build (or rebuild) our local Eth2 ENR using the libp2p secp256k1 key.
///
/// Eth2 custom fields follow Lighthouse's encoding (see
/// `lighthouse_network/src/discovery/enr.rs`):
///   - `eth2`  : RLP byte string of SSZ(`ENRForkID { fork_digest,
///               next_fork_version, next_fork_epoch }`).
///   - `attnets` / `syncnets`: RLP byte string of the SSZ-serialised
///     Bitvector (caller passes the already-SSZ'd bytes).
///   - `cgc`   : RLP-encoded u64 (PeerDAS / EIP-7594).
fn build_local_enr(
    enr_key: &CombinedKey,
    cfg: &NetworkConfig,
    tcp_port: u16,
    quic_port: u16,
    seq: u64,
) -> Result<Enr<CombinedKey>, Box<dyn std::error::Error>> {
    use bytes::Bytes;
    let mut builder = Enr::builder();
    builder.seq(seq);
    builder.tcp4(tcp_port);
    builder.udp4(tcp_port);
    // libp2p QUIC (UDP) listening port. p2p-interface lists `quic`/`quic6`
    // among the MAY ENR entries; advertising them is what makes us dialable
    // over the primary transport. The enr crate has no quic builder helper,
    // so write the raw key the way Lighthouse does (RLP-encoded u16).
    builder.add_value("quic", &quic_port);
    if let Some(ip_str) = &cfg.external_ip {
        if let Ok(ip) = ip_str.parse::<IpAddr>() {
            if ip.is_ipv6() {
                builder.add_value("quic6", &quic_port);
            }
            builder.ip(ip);
        }
    }
    // eth2 = SSZ(ENRForkID): fork_digest (4) || next_fork_version (4) || next_fork_epoch (u64 LE) = 16 bytes.
    let mut eth2_bytes = Vec::with_capacity(16);
    eth2_bytes.extend_from_slice(if cfg.fork_digest.len() >= 4 {
        &cfg.fork_digest[..4]
    } else {
        &[0u8; 4]
    });
    eth2_bytes.extend_from_slice(if cfg.next_fork_version.len() >= 4 {
        &cfg.next_fork_version[..4]
    } else {
        &[0u8; 4]
    });
    eth2_bytes.extend_from_slice(&cfg.next_fork_epoch.to_le_bytes());
    builder.add_value::<Bytes>("eth2", &Bytes::from(eth2_bytes));
    builder.add_value::<Bytes>("attnets", &Bytes::from(cfg.attnets.clone()));
    builder.add_value::<Bytes>("syncnets", &Bytes::from(cfg.syncnets.clone()));
    builder.add_value("cgc", &cfg.cgc);
    Ok(builder.build(enr_key)?)
}

/// Decompressed gossipsub message (Python sees the original SSZ payload).
#[pyclass]
pub struct GossipMessage {
    #[pyo3(get)]
    pub topic: String,
    #[pyo3(get)]
    pub data: Vec<u8>,
    #[pyo3(get)]
    pub from_peer: String,
    #[pyo3(get)]
    pub message_id: Vec<u8>,
}

#[pyfunction]
pub fn generate_keypair() -> PyResult<(Vec<u8>, String)> {
    let key = identity::Keypair::generate_secp256k1();
    let peer_id = key.public().to_peer_id();
    let bytes = key
        .to_protobuf_encoding()
        .map_err(|e| PyRuntimeError::new_err(format!("encoding key: {e}")))?;
    Ok((bytes, peer_id.to_string()))
}

enum Command {
    Subscribe(String),
    Publish { topic: String, data: Vec<u8> },
    Dial(Vec<Multiaddr>),
    SendStatus { peer: String, status: StatusMessage },
    AnswerStatus { id: u64, status: StatusMessage },
    SendPing { peer: String, ping: PingMessage },
    AnswerPing { id: u64, pong: PingMessage },
    SendGoodbye { peer: String, goodbye: GoodbyeMessage },
    AnswerGoodbye { id: u64, goodbye: GoodbyeMessage },
    RequestMetadata { peer: String },
    AnswerMetadata { id: u64, metadata: MetaDataMessage },
    RequestBlocksByRange { peer: String, request: BlocksByRangeRequest },
    AnswerBlocksByRange { id: u64, response: BlocksByRangeResponse },
    RequestBlocksByRoot { peer: String, request: BlocksByRootRequest },
    AnswerBlocksByRoot { id: u64, response: BlocksByRootResponse },
    RequestRaw { peer: String, request: RawRpcRequest },
    AnswerRaw { id: u64, response: RawRpcResponse },
    Shutdown,
}

#[pyclass]
pub struct Network {
    runtime: Arc<Runtime>,
    cmd_tx: Sender<Command>,
    msg_rx: Mutex<Receiver<GossipMessage>>,
    status_rx: Mutex<Receiver<StatusEvent>>,
    ping_rx: Mutex<Receiver<PingEvent>>,
    goodbye_rx: Mutex<Receiver<GoodbyeEvent>>,
    metadata_rx: Mutex<Receiver<MetadataEvent>>,
    by_range_rx: Mutex<Receiver<BlocksByRangeEvent>>,
    by_root_rx: Mutex<Receiver<BlocksByRootEvent>>,
    raw_rx: Mutex<Receiver<RawRpcEvent>>,
    local_peer_id: String,
    listen_addrs: Arc<Mutex<Vec<String>>>,
    connected_peers: Arc<Mutex<HashMap<String, &'static str>>>,
    /// peer_id_str → base64 `enr:...` string, populated from discv5
    /// discoveries (including bootnodes). Surfaced via
    /// `/eth/v1/node/peers` (beacon-APIs).
    peer_enrs: Arc<Mutex<HashMap<String, String>>>,
    /// peer_id_str → libp2p identify agent_version string. Populated
    /// when the remote peer completes the identify handshake. Optional
    /// field per beacon-APIs PR #606.
    peer_agent_versions: Arc<Mutex<HashMap<String, String>>>,
    /// peer_id_str → client-native peer score (PR #606 `score` field).
    /// Pure plumbing: nothing writes to this map from inside the swarm
    /// today (gossipsub scoring is intentionally off — see the comment
    /// where we build the gossipsub behaviour). Python wires `set_peer_score`
    /// when/if it tracks per-peer scores.
    peer_scores: Arc<Mutex<HashMap<String, f64>>>,
    /// peer_id_str → bounded ring buffer of recent PR #606
    /// `PeerScoreReason` values. Most-recent event first; capped at
    /// `PEER_DOWNSCORE_REASONS_CAP`. Strings aren't validated against
    /// the spec enum here — the spec says consumers SHOULD tolerate
    /// unknown values, so we surface whatever Python pushes verbatim.
    peer_downscore_reasons: Arc<Mutex<HashMap<String, VecDeque<String>>>>,
    /// secp256k1 key for ENR signing (cloned from the libp2p keypair).
    enr_key: Arc<CombinedKey>,
    /// The latest signed local ENR. Replaced on update_enr_*.
    local_enr: Arc<Mutex<Enr<CombinedKey>>>,
    /// ENR seq_number — bumped on every rebuild so peers re-fetch.
    enr_seq: Arc<Mutex<u64>>,
    /// Cached for ENR rebuilds.
    cfg: Arc<Mutex<NetworkConfig>>,
    tcp_port: u16,
    quic_port: u16,
    /// Latest StatusMessage snapshot pushed from Python. When `Some`, the
    /// swarm task answers inbound Status RPC requests immediately from this
    /// cache, avoiding the round-trip into Python (which can stall multiple
    /// seconds behind the GIL during state_transition / BLS verification —
    /// long enough to blow prysm's 5s ttfbTimeout and earn a downscore).
    cached_status: Arc<Mutex<Option<StatusMessage>>>,
}

#[pymethods]
impl Network {
    #[staticmethod]
    pub fn start(config: NetworkConfig) -> PyResult<Self> {
        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("consensoor-p2p")
                .build()
                .map_err(|e| PyRuntimeError::new_err(format!("tokio: {e}")))?,
        );

        let key = identity::Keypair::generate_secp256k1();
        let local_peer_id = key.public().to_peer_id();
        let local_peer_id_str = local_peer_id.to_string();

        // Bridge libp2p secp256k1 secret bytes into an enr::CombinedKey so
        // we can sign the local ENR with the same identity that drives the
        // libp2p PeerId. libp2p's SecretKey is a wrapper around
        // k256::ecdsa::SigningKey, and `secp256k1_from_bytes` accepts the
        // 32-byte raw form.
        let secp_kp = key
            .clone()
            .try_into_secp256k1()
            .map_err(|e| PyRuntimeError::new_err(format!("secp256k1 keypair: {e}")))?;
        let mut secret_bytes = secp_kp.secret().to_bytes();
        let enr_key = CombinedKey::secp256k1_from_bytes(&mut secret_bytes)
            .map_err(|e| PyRuntimeError::new_err(format!("enr secp256k1: {e}")))?;
        // Second copy for discv5 — `secp256k1_from_bytes` zeroizes its input,
        // and `CombinedKey` itself isn't Clone.
        let mut secret_bytes_for_discv5 = secp_kp.secret().to_bytes();
        let discv5_enr_key = CombinedKey::secp256k1_from_bytes(&mut secret_bytes_for_discv5)
            .map_err(|e| PyRuntimeError::new_err(format!("discv5 secp256k1: {e}")))?;

        let listen_addr: Multiaddr = config
            .listen_addr
            .parse()
            .map_err(|e| PyValueError::new_err(format!("listen_addr parse: {e}")))?;

        // Pull out the tcp port for the ENR (Multiaddr like /ip4/.../tcp/9000).
        let tcp_port = parse_tcp_port(&listen_addr).unwrap_or(9000);
        // QUIC shares neither the TCP port (different transport) nor the
        // discv5 UDP socket (which binds tcp_port), so default to tcp+1 —
        // the same convention Lighthouse uses.
        let quic_port = config.quic_port.unwrap_or_else(|| tcp_port.wrapping_add(1));

        let initial_enr = build_local_enr(&enr_key, &config, tcp_port, quic_port, 1)
            .map_err(|e| PyRuntimeError::new_err(format!("build local ENR: {e}")))?;
        tracing::info!("local ENR: {}", initial_enr.to_base64());

        let dial_targets: Vec<Vec<Multiaddr>> = config
            .bootnodes
            .iter()
            .map(|b| {
                bootnode::parse_dial_targets(b)
                    .map_err(|e| PyValueError::new_err(format!("bootnode {b}: {e}")))
            })
            .collect::<Result<_, _>>()?;

        // Parse bootnodes that look like ENRs into actual Enr<CombinedKey>
        // values for the discv5 routing table. Multiaddr-only bootnodes are
        // skipped (discv5 needs an ENR to walk the network from).
        let bootnode_enrs: Vec<Enr<CombinedKey>> = config
            .bootnodes
            .iter()
            .filter(|s| s.starts_with("enr:"))
            .filter_map(|s| s.parse::<Enr<CombinedKey>>().ok())
            .collect();

        let agent_version = config.agent_version.clone();

        let (cmd_tx, cmd_rx) = bounded::<Command>(64);
        let (msg_tx, msg_rx) = bounded::<GossipMessage>(2048);
        let (status_tx, status_rx) = bounded::<StatusEvent>(256);
        let (ping_tx, ping_rx) = bounded::<PingEvent>(256);
        let (goodbye_tx, goodbye_rx) = bounded::<GoodbyeEvent>(256);
        let (metadata_tx, metadata_rx) = bounded::<MetadataEvent>(256);
        let (by_range_tx, by_range_rx) = bounded::<BlocksByRangeEvent>(64);
        let (by_root_tx, by_root_rx) = bounded::<BlocksByRootEvent>(64);
        let (raw_tx, raw_rx) = bounded::<RawRpcEvent>(256);
        let listen_addrs = Arc::new(Mutex::new(Vec::<String>::new()));
        let listen_addrs_clone = listen_addrs.clone();
        let connected_peers = Arc::new(Mutex::new(HashMap::<String, &'static str>::new()));
        let connected_peers_clone = connected_peers.clone();
        let peer_enrs = Arc::new(Mutex::new(HashMap::<String, String>::new()));
        let peer_enrs_clone = peer_enrs.clone();
        let peer_agent_versions = Arc::new(Mutex::new(HashMap::<String, String>::new()));
        let peer_agent_versions_clone = peer_agent_versions.clone();
        let peer_scores = Arc::new(Mutex::new(HashMap::<String, f64>::new()));
        let peer_scores_clone = peer_scores.clone();
        let peer_downscore_reasons =
            Arc::new(Mutex::new(HashMap::<String, VecDeque<String>>::new()));
        let peer_downscore_reasons_clone = peer_downscore_reasons.clone();

        let cached_status: Arc<Mutex<Option<StatusMessage>>> = Arc::new(Mutex::new(None));
        let cached_status_swarm = cached_status.clone();

        let runtime_clone = runtime.clone();
        let discv5_local_enr = initial_enr.clone();
        runtime_clone.spawn(async move {
            if let Err(e) = run_swarm(
                key,
                listen_addr,
                dial_targets,
                agent_version,
                cmd_rx,
                msg_tx,
                status_tx,
                ping_tx,
                goodbye_tx,
                metadata_tx,
                by_range_tx,
                by_root_tx,
                raw_tx,
                listen_addrs_clone,
                connected_peers_clone,
                peer_enrs_clone,
                peer_agent_versions_clone,
                peer_scores_clone,
                peer_downscore_reasons_clone,
                discv5_local_enr,
                discv5_enr_key,
                bootnode_enrs,
                tcp_port,
                quic_port,
                cached_status_swarm,
            )
            .await
            {
                tracing::error!("p2p swarm exited: {e}");
            }
        });

        Ok(Self {
            runtime,
            cmd_tx,
            msg_rx: Mutex::new(msg_rx),
            status_rx: Mutex::new(status_rx),
            ping_rx: Mutex::new(ping_rx),
            goodbye_rx: Mutex::new(goodbye_rx),
            metadata_rx: Mutex::new(metadata_rx),
            by_range_rx: Mutex::new(by_range_rx),
            by_root_rx: Mutex::new(by_root_rx),
            raw_rx: Mutex::new(raw_rx),
            local_peer_id: local_peer_id_str,
            listen_addrs,
            connected_peers,
            peer_enrs,
            peer_agent_versions,
            peer_scores,
            peer_downscore_reasons,
            enr_key: Arc::new(enr_key),
            local_enr: Arc::new(Mutex::new(initial_enr)),
            enr_seq: Arc::new(Mutex::new(1)),
            cfg: Arc::new(Mutex::new(config)),
            tcp_port,
            quic_port,
            cached_status,
        })
    }

    /// Return the current local ENR as a base64 `enr:` string.
    pub fn enr(&self) -> String {
        self.local_enr.lock().to_base64()
    }

    /// Rebuild + re-sign the local ENR with new Eth2 fields, bumping seq.
    /// Mirrors the dynamic adjustments described in
    /// `consensus-specs/specs/fulu/validator.md` (cgc bumps, fork digest
    /// rotations).
    #[pyo3(signature = (fork_digest=None, next_fork_version=None, next_fork_epoch=None, attnets=None, syncnets=None, cgc=None, external_ip=None))]
    pub fn update_enr(
        &self,
        fork_digest: Option<Vec<u8>>,
        next_fork_version: Option<Vec<u8>>,
        next_fork_epoch: Option<u64>,
        attnets: Option<Vec<u8>>,
        syncnets: Option<Vec<u8>>,
        cgc: Option<u64>,
        external_ip: Option<String>,
    ) -> PyResult<String> {
        let mut cfg = self.cfg.lock();
        if let Some(v) = fork_digest {
            cfg.fork_digest = v;
        }
        if let Some(v) = next_fork_version {
            cfg.next_fork_version = v;
        }
        if let Some(v) = next_fork_epoch {
            cfg.next_fork_epoch = v;
        }
        if let Some(v) = attnets {
            cfg.attnets = v;
        }
        if let Some(v) = syncnets {
            cfg.syncnets = v;
        }
        if let Some(v) = cgc {
            cfg.cgc = v;
        }
        if let Some(v) = external_ip {
            cfg.external_ip = Some(v);
        }
        let mut seq = self.enr_seq.lock();
        *seq += 1;
        let new_enr = build_local_enr(&self.enr_key, &cfg, self.tcp_port, self.quic_port, *seq)
            .map_err(|e| PyRuntimeError::new_err(format!("rebuild ENR: {e}")))?;
        let b64 = new_enr.to_base64();
        *self.local_enr.lock() = new_enr;
        Ok(b64)
    }

    /// Snapshot of currently-connected peer IDs (as base58 strings).
    pub fn connected_peers(&self) -> Vec<String> {
        self.connected_peers.lock().keys().cloned().collect()
    }

    /// Snapshot of currently-connected peers as `(peer_id, direction)` pairs,
    /// where direction is `"inbound"` or `"outbound"` per the libp2p
    /// `ConnectedPoint` for the established connection. Surfaced via the
    /// beacon API `/eth/v1/node/peers` endpoint.
    pub fn connected_peers_with_direction(&self) -> Vec<(String, String)> {
        self.connected_peers
            .lock()
            .iter()
            .map(|(peer_id, direction)| (peer_id.clone(), (*direction).to_string()))
            .collect()
    }

    /// Like `connected_peers_with_direction`, but also returns the per-peer
    /// metadata used by `/eth/v1/node/peers` (beacon-APIs PR #606):
    ///
    /// `(peer_id, direction, enr, agent_version, score, downscore_reasons)`
    ///
    /// - `enr`: base64 ENR; empty when discv5 never surfaced one.
    /// - `agent_version`: libp2p identify string; empty until handshake.
    /// - `score`: client-native score; `None` when nothing recorded one.
    /// - `downscore_reasons`: ring buffer, most-recent first; empty when
    ///   no events recorded.
    pub fn connected_peers_with_meta(
        &self,
    ) -> Vec<(String, String, String, String, Option<f64>, Vec<String>)> {
        let enrs = self.peer_enrs.lock();
        let agents = self.peer_agent_versions.lock();
        let scores = self.peer_scores.lock();
        let reasons = self.peer_downscore_reasons.lock();
        self.connected_peers
            .lock()
            .iter()
            .map(|(peer_id, direction)| {
                let downscore = reasons
                    .get(peer_id)
                    .map(|q| q.iter().cloned().collect::<Vec<_>>())
                    .unwrap_or_default();
                (
                    peer_id.clone(),
                    (*direction).to_string(),
                    enrs.get(peer_id).cloned().unwrap_or_default(),
                    agents.get(peer_id).cloned().unwrap_or_default(),
                    scores.get(peer_id).copied(),
                    downscore,
                )
            })
            .collect()
    }

    /// Look up the cached base64 ENR for a connected peer by its string
    /// PeerId. Returns `None` if discv5 never surfaced an ENR for this
    /// peer (e.g. inbound connections from peers we didn't discover).
    pub fn peer_enr(&self, peer_id: &str) -> Option<String> {
        self.peer_enrs.lock().get(peer_id).cloned()
    }

    /// Overwrite the client-native score for `peer_id`. Surfaced as the
    /// PR #606 `score` field. Pure plumbing — gossipsub scoring is off,
    /// so nothing inside the binding calls this today; the Python layer
    /// owns score policy. The value is clamped to
    /// `[PEER_SCORE_MIN, PEER_SCORE_MAX]`.
    pub fn set_peer_score(&self, peer_id: &str, score: f64) {
        self.peer_scores
            .lock()
            .insert(peer_id.to_string(), score.clamp(PEER_SCORE_MIN, PEER_SCORE_MAX));
    }

    /// Push a PR #606 `PeerScoreReason` enum value into the per-peer ring
    /// buffer (most-recent first, capped at `PEER_DOWNSCORE_REASONS_CAP`)
    /// and atomically apply `score_delta` to the peer's running score
    /// (defaults to 0.0 — pass a negative number to penalize). `reason`
    /// isn't validated against the enum: the spec tells consumers to
    /// tolerate unknown values, and clients with finer-grained internal
    /// tags are expected to do their own mapping.
    #[pyo3(signature = (peer_id, reason, score_delta = 0.0))]
    pub fn record_peer_score_event(&self, peer_id: &str, reason: String, score_delta: f64) {
        {
            let mut map = self.peer_downscore_reasons.lock();
            let q = map.entry(peer_id.to_string()).or_default();
            q.push_front(reason);
            while q.len() > PEER_DOWNSCORE_REASONS_CAP {
                q.pop_back();
            }
        }
        if score_delta != 0.0 {
            let mut scores = self.peer_scores.lock();
            let entry = scores.entry(peer_id.to_string()).or_insert(0.0);
            *entry = (*entry + score_delta).clamp(PEER_SCORE_MIN, PEER_SCORE_MAX);
        }
    }

    pub fn peer_id(&self) -> String {
        self.local_peer_id.clone()
    }

    pub fn listen_addresses(&self) -> Vec<String> {
        self.listen_addrs.lock().clone()
    }

    pub fn subscribe(&self, topic: String) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::Subscribe(topic))
            .map_err(|e| PyRuntimeError::new_err(format!("subscribe: {e}")))
    }

    /// Publish raw uncompressed SSZ payload. The Rust side handles snappy
    /// compression and Eth2 message-id calculation.
    pub fn publish(&self, topic: String, data: Vec<u8>) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::Publish { topic, data })
            .map_err(|e| PyRuntimeError::new_err(format!("publish: {e}")))
    }

    pub fn dial(&self, addr: String) -> PyResult<()> {
        let addrs = bootnode::parse_dial_targets(&addr)
            .map_err(|e| PyValueError::new_err(format!("dial addr: {e}")))?;
        self.cmd_tx
            .send_blocking(Command::Dial(addrs))
            .map_err(|e| PyRuntimeError::new_err(format!("dial: {e}")))
    }

    pub fn send_status(&self, peer: String, status: StatusMessage) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::SendStatus { peer, status })
            .map_err(|e| PyRuntimeError::new_err(format!("send_status: {e}")))
    }

    pub fn answer_status(&self, request_id: u64, status: StatusMessage) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::AnswerStatus {
                id: request_id,
                status,
            })
            .map_err(|e| PyRuntimeError::new_err(format!("answer_status: {e}")))
    }

    /// Install a StatusMessage snapshot the swarm task will use to answer
    /// inbound Status RPC requests directly, without notifying Python. The
    /// caller should refresh this whenever head_root / head_slot /
    /// finalized_checkpoint changes. As long as a snapshot is present,
    /// inbound Status responses are not subject to Python GIL pauses.
    pub fn set_cached_status(&self, status: StatusMessage) {
        *self.cached_status.lock() = Some(status);
    }

    /// Drop the cached StatusMessage. Inbound Status requests revert to the
    /// Python responder path via `next_status` / `answer_status`.
    pub fn clear_cached_status(&self) {
        *self.cached_status.lock() = None;
    }

    pub fn send_ping(&self, peer: String, ping: PingMessage) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::SendPing { peer, ping })
            .map_err(|e| PyRuntimeError::new_err(format!("send_ping: {e}")))
    }

    pub fn answer_ping(&self, request_id: u64, pong: PingMessage) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::AnswerPing { id: request_id, pong })
            .map_err(|e| PyRuntimeError::new_err(format!("answer_ping: {e}")))
    }

    pub fn send_goodbye(&self, peer: String, goodbye: GoodbyeMessage) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::SendGoodbye { peer, goodbye })
            .map_err(|e| PyRuntimeError::new_err(format!("send_goodbye: {e}")))
    }

    pub fn answer_goodbye(&self, request_id: u64, goodbye: GoodbyeMessage) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::AnswerGoodbye { id: request_id, goodbye })
            .map_err(|e| PyRuntimeError::new_err(format!("answer_goodbye: {e}")))
    }

    pub fn request_metadata(&self, peer: String) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::RequestMetadata { peer })
            .map_err(|e| PyRuntimeError::new_err(format!("request_metadata: {e}")))
    }

    pub fn answer_metadata(&self, request_id: u64, metadata: MetaDataMessage) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::AnswerMetadata {
                id: request_id,
                metadata,
            })
            .map_err(|e| PyRuntimeError::new_err(format!("answer_metadata: {e}")))
    }

    pub fn request_blocks_by_range(
        &self,
        peer: String,
        start_slot: u64,
        count: u64,
    ) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::RequestBlocksByRange {
                peer,
                request: BlocksByRangeRequest::new(start_slot, count),
            })
            .map_err(|e| PyRuntimeError::new_err(format!("request_blocks_by_range: {e}")))
    }

    pub fn answer_blocks_by_range(
        &self,
        request_id: u64,
        response: BlocksByRangeResponse,
    ) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::AnswerBlocksByRange {
                id: request_id,
                response,
            })
            .map_err(|e| PyRuntimeError::new_err(format!("answer_blocks_by_range: {e}")))
    }

    #[pyo3(signature = (timeout_ms=None))]
    pub fn next_blocks_by_range<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Option<Py<BlocksByRangeEvent>>> {
        let rx = self.by_range_rx.lock().clone();
        let runtime = self.runtime.clone();
        let result = py.allow_threads(|| match timeout_ms {
            Some(ms) => runtime.block_on(async move {
                tokio::time::timeout(Duration::from_millis(ms), rx.recv())
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            }),
            None => runtime.block_on(async move { rx.recv().await.ok() }),
        });
        match result {
            Some(ev) => Ok(Some(Py::new(py, ev)?)),
            None => Ok(None),
        }
    }

    /// Send a raw req/resp request on one of the generic protocols
    /// (see `raw_rpc::PROTO_*`). The SSZ payload is built in Python.
    pub fn request_raw_rpc(&self, peer: String, protocol: String, payload: Vec<u8>) -> PyResult<()> {
        let request = RawRpcRequest { protocol, payload };
        self.cmd_tx
            .send_blocking(Command::RequestRaw { peer, request })
            .map_err(|e| PyRuntimeError::new_err(format!("request_raw_rpc: {e}")))
    }

    pub fn answer_raw_rpc(&self, request_id: u64, response: RawRpcResponse) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::AnswerRaw {
                id: request_id,
                response,
            })
            .map_err(|e| PyRuntimeError::new_err(format!("answer_raw_rpc: {e}")))
    }

    #[pyo3(signature = (timeout_ms=None))]
    pub fn next_raw_rpc<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Option<Py<RawRpcEvent>>> {
        let rx = self.raw_rx.lock().clone();
        let runtime = self.runtime.clone();
        let result = py.allow_threads(|| match timeout_ms {
            Some(ms) => runtime.block_on(async move {
                tokio::time::timeout(Duration::from_millis(ms), rx.recv())
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            }),
            None => runtime.block_on(async move { rx.recv().await.ok() }),
        });
        match result {
            Some(ev) => Ok(Some(Py::new(py, ev)?)),
            None => Ok(None),
        }
    }

    pub fn request_blocks_by_root(&self, peer: String, roots: Vec<u8>) -> PyResult<()> {
        let request = BlocksByRootRequest::new(roots)?;
        self.cmd_tx
            .send_blocking(Command::RequestBlocksByRoot { peer, request })
            .map_err(|e| PyRuntimeError::new_err(format!("request_blocks_by_root: {e}")))
    }

    pub fn answer_blocks_by_root(
        &self,
        request_id: u64,
        response: BlocksByRootResponse,
    ) -> PyResult<()> {
        self.cmd_tx
            .send_blocking(Command::AnswerBlocksByRoot {
                id: request_id,
                response,
            })
            .map_err(|e| PyRuntimeError::new_err(format!("answer_blocks_by_root: {e}")))
    }

    #[pyo3(signature = (timeout_ms=None))]
    pub fn next_blocks_by_root<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Option<Py<BlocksByRootEvent>>> {
        let rx = self.by_root_rx.lock().clone();
        let runtime = self.runtime.clone();
        let result = py.allow_threads(|| match timeout_ms {
            Some(ms) => runtime.block_on(async move {
                tokio::time::timeout(Duration::from_millis(ms), rx.recv())
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            }),
            None => runtime.block_on(async move { rx.recv().await.ok() }),
        });
        match result {
            Some(ev) => Ok(Some(Py::new(py, ev)?)),
            None => Ok(None),
        }
    }

    /// Block until a gossipsub message arrives or `timeout_ms` elapses.
    #[pyo3(signature = (timeout_ms=None))]
    pub fn next_message<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Option<Py<GossipMessage>>> {
        let rx = self.msg_rx.lock().clone();
        let runtime = self.runtime.clone();
        // Release the GIL while we sit on the rust channel — otherwise a
        // 1-second poll across four daemon threads serialises every other
        // python thread (incl. the asyncio loop and beacon API thread) for
        // up to 4 seconds at a time.
        let result = py.allow_threads(|| match timeout_ms {
            Some(ms) => runtime.block_on(async move {
                tokio::time::timeout(Duration::from_millis(ms), rx.recv())
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            }),
            None => runtime.block_on(async move { rx.recv().await.ok() }),
        });
        match result {
            Some(msg) => Ok(Some(Py::new(py, msg)?)),
            None => Ok(None),
        }
    }

    /// Block until a Status RPC event arrives.
    #[pyo3(signature = (timeout_ms=None))]
    pub fn next_status<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Option<Py<StatusEvent>>> {
        let rx = self.status_rx.lock().clone();
        let runtime = self.runtime.clone();
        let result = py.allow_threads(|| match timeout_ms {
            Some(ms) => runtime.block_on(async move {
                tokio::time::timeout(Duration::from_millis(ms), rx.recv())
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            }),
            None => runtime.block_on(async move { rx.recv().await.ok() }),
        });
        match result {
            Some(ev) => Ok(Some(Py::new(py, ev)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (timeout_ms=None))]
    pub fn next_ping<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Option<Py<PingEvent>>> {
        let rx = self.ping_rx.lock().clone();
        let runtime = self.runtime.clone();
        let result = py.allow_threads(|| match timeout_ms {
            Some(ms) => runtime.block_on(async move {
                tokio::time::timeout(Duration::from_millis(ms), rx.recv())
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            }),
            None => runtime.block_on(async move { rx.recv().await.ok() }),
        });
        match result {
            Some(ev) => Ok(Some(Py::new(py, ev)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (timeout_ms=None))]
    pub fn next_goodbye<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Option<Py<GoodbyeEvent>>> {
        let rx = self.goodbye_rx.lock().clone();
        let runtime = self.runtime.clone();
        let result = py.allow_threads(|| match timeout_ms {
            Some(ms) => runtime.block_on(async move {
                tokio::time::timeout(Duration::from_millis(ms), rx.recv())
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            }),
            None => runtime.block_on(async move { rx.recv().await.ok() }),
        });
        match result {
            Some(ev) => Ok(Some(Py::new(py, ev)?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (timeout_ms=None))]
    pub fn next_metadata<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Option<Py<MetadataEvent>>> {
        let rx = self.metadata_rx.lock().clone();
        let runtime = self.runtime.clone();
        let result = py.allow_threads(|| match timeout_ms {
            Some(ms) => runtime.block_on(async move {
                tokio::time::timeout(Duration::from_millis(ms), rx.recv())
                    .await
                    .ok()
                    .and_then(|r| r.ok())
            }),
            None => runtime.block_on(async move { rx.recv().await.ok() }),
        });
        match result {
            Some(ev) => Ok(Some(Py::new(py, ev)?)),
            None => Ok(None),
        }
    }

    pub fn shutdown(&self) -> PyResult<()> {
        let _ = self.cmd_tx.send_blocking(Command::Shutdown);
        Ok(())
    }
}

async fn run_swarm(
    key: identity::Keypair,
    listen_addr: Multiaddr,
    dial_targets: Vec<Vec<Multiaddr>>,
    agent_version: String,
    cmd_rx: Receiver<Command>,
    msg_tx: Sender<GossipMessage>,
    status_tx: Sender<StatusEvent>,
    ping_tx: Sender<PingEvent>,
    goodbye_tx: Sender<GoodbyeEvent>,
    metadata_tx: Sender<MetadataEvent>,
    by_range_tx: Sender<BlocksByRangeEvent>,
    by_root_tx: Sender<BlocksByRootEvent>,
    raw_tx: Sender<RawRpcEvent>,
    listen_addrs: Arc<Mutex<Vec<String>>>,
    connected_peers: Arc<Mutex<HashMap<String, &'static str>>>,
    peer_enrs: Arc<Mutex<HashMap<String, String>>>,
    peer_agent_versions: Arc<Mutex<HashMap<String, String>>>,
    peer_scores: Arc<Mutex<HashMap<String, f64>>>,
    peer_downscore_reasons: Arc<Mutex<HashMap<String, VecDeque<String>>>>,
    discv5_local_enr: Enr<CombinedKey>,
    discv5_enr_key: CombinedKey,
    bootnode_enrs: Vec<Enr<CombinedKey>>,
    udp_port: u16,
    quic_port: u16,
    cached_status: Arc<Mutex<Option<StatusMessage>>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let local_peer_id = key.public().to_peer_id();

    // Offer both yamux and mplex per consensus-specs phase0/p2p-interface.md:
    // mplex is MUST-support, yamux is MAY-support but MUST take precedence
    // when both are advertised. SelectUpgrade negotiates the first variant
    // the peer accepts, so listing yamux first matches the precedence rule
    // for peers that also support both (lighthouse, prysm, teku, grandine).
    // Peers that ONLY know mplex (lodestar js-libp2p, nimbus nim-libp2p)
    // fall through and negotiate mplex.
    let tcp_transport = tcp::tokio::Transport::default()
        .upgrade(upgrade::Version::V1)
        .authenticate(noise::Config::new(&key)?)
        .multiplex(upgrade::SelectUpgrade::new(
            yamux::Config::default(),
            libp2p_mplex::Config::default(),
        ))
        .boxed();

    // QUIC is the MUST-support primary transport since consensus-specs
    // PR #5330; TCP above stays as the MUST-support fallback. QUIC skips
    // the Noise/muxer upgrade path entirely — TLS 1.3 (libp2p tls spec)
    // and native stream multiplexing are part of the transport itself.
    // QUIC first in the OrTransport so quic-v1 multiaddrs are claimed by
    // it and everything else falls through to TCP.
    let quic_transport =
        libp2p::quic::tokio::Transport::new(libp2p::quic::Config::new(&key));

    let transport = quic_transport
        .map(|(peer_id, muxer), _| (peer_id, StreamMuxerBox::new(muxer)))
        .or_transport(tcp_transport)
        .map(|either, _| either.into_inner())
        .boxed();

    // Eth2 gossipsub configuration per consensus-specs phase0/p2p-interface.md
    // and lighthouse_network/src/config.rs:496-516 (Average load profile,
    // adapted to High load timing matching prysm/teku):
    //   D=8, D_low=6, D_high=12 (lighthouse Average uses 10), mesh_outbound 2
    //   heartbeat 700ms, history 12/3, fanout_ttl 60s
    //   duplicate_cache_time = SLOTS_PER_EPOCH × slot_duration × 2 (EIP-7045
    //     post-Deneb attestations are valid for 2 epochs)
    //   GOSSIP_MAX_SIZE 10 MiB
    //   flood_publish(false), allow_self_origin(true), max_messages_per_rpc(500)
    //
    // The duplicate_cache_time on mainnet = 32 × 12 × 2 = 768s. We can't read
    // the live network config from rust without threading it through, so we
    // pin to 768s as a safe upper bound — works for mainnet/holesky/sepolia
    // and any minimal-preset devnet (smaller cache window than necessary,
    // but not wrong).
    let gossipsub_config = gossipsub::ConfigBuilder::default()
        .heartbeat_interval(Duration::from_millis(700))
        .heartbeat_initial_delay(Duration::from_millis(500))
        .mesh_n(8)
        .mesh_n_low(6)
        .mesh_n_high(12)
        .mesh_outbound_min(2)
        .gossip_lazy(6)
        .history_length(12)
        .history_gossip(3)
        .fanout_ttl(Duration::from_secs(60))
        .duplicate_cache_time(Duration::from_secs(768))
        .max_messages_per_rpc(Some(500))
        .flood_publish(false)
        .allow_self_origin(true)
        .validation_mode(ValidationMode::Anonymous)
        .max_transmit_size(10 * 1024 * 1024)
        .message_id_fn(gossip::message_id_eth2)
        .build()
        .map_err(|e| -> Box<dyn std::error::Error> { Box::from(e.to_string()) })?;

    let gossipsub = gossipsub::Behaviour::new(
        gossipsub::MessageAuthenticity::Anonymous,
        gossipsub_config,
    )
    .map_err(|e| -> Box<dyn std::error::Error> { Box::from(e.to_string()) })?;
    // NOTE: Eth2 peer-scoring is intentionally NOT enabled here yet. With
    // libp2p scoring on but per-topic params empty (we don't have proper
    // P1..P4 wired yet), our local mesh maintenance prunes peers that
    // haven't accrued positive topic score — i.e. every peer at startup.
    // Result: our publishes find zero mesh peers and go nowhere, while
    // we still receive their messages. Re-enable once per-topic params are
    // populated; see crate::peer_score for the threshold/global params.

    let identify = identify::Behaviour::new(
        identify::Config::new(format!("/eth2/beacon_chain/req/status/2"), key.public())
            .with_agent_version(agent_version),
    );

    // libp2p::ping is intentionally NOT included — see Eth2Behaviour comment.

    let behaviour = Eth2Behaviour {
        gossipsub,
        identify,
        status: rpc::new_status_behaviour(),
        eth2_ping: rpc::new_ping_behaviour(),
        goodbye: rpc::new_goodbye_behaviour(),
        metadata: rpc::new_metadata_behaviour(),
        blocks_by_range: blocks_by_range::new_blocks_by_range_behaviour(),
        blocks_by_root: blocks_by_root::new_blocks_by_root_behaviour(),
        envelopes_by_root: raw_rpc::new_raw_rpc_behaviour(raw_rpc::PROTO_ENVELOPES_BY_ROOT),
        columns_by_root: raw_rpc::new_raw_rpc_behaviour(raw_rpc::PROTO_COLUMNS_BY_ROOT),
        columns_by_range: raw_rpc::new_raw_rpc_behaviour(raw_rpc::PROTO_COLUMNS_BY_RANGE),
        inclusion_lists_by_indices: raw_rpc::new_raw_rpc_behaviour(
            raw_rpc::PROTO_INCLUSION_LISTS_BY_INDICES,
        ),
    };

    // Swarm config based on lighthouse_network::service `with_executor` block
    // (lighthouse/beacon_node/lighthouse_network/src/service/mod.rs:484-489).
    // Lighthouse uses idle_connection_timeout=10s but relies on its
    // `peer_manager::Behaviour` to keep connections alive. We don't have that
    // yet — without an active keep-alive Behaviour, the swarm sees zero
    // protocol activity between gossipsub heartbeats and closes connections
    // with cause=KeepAliveTimeout ~30-60s after establishment.
    //
    // Until we port peer_manager, use a 1-hour idle ceiling. Connections still
    // close when a peer goes away (TCP reset / FIN), Goodbye RPC fires, or
    // explicit disconnect — we just stop punishing healthy long-lived peers.
    let mut swarm = Swarm::new(
        transport,
        behaviour,
        local_peer_id,
        libp2p::swarm::Config::with_tokio_executor()
            .with_notify_handler_buffer_size(
                std::num::NonZeroUsize::new(7).expect("non-zero"),
            )
            .with_per_connection_event_buffer_size(4)
            .with_idle_connection_timeout(Duration::from_secs(3600))
            .with_dial_concurrency_factor(
                std::num::NonZeroU8::new(1).expect("non-zero"),
            ),
    );

    swarm.listen_on(listen_addr.clone())?;

    // QUIC listener: same interface as the TCP listen addr, UDP quic_port.
    // Per p2p-interface, a supported transport MUST be enabled for both
    // dialing and listening. Non-fatal on failure (e.g. port already
    // bound) — we keep running TCP-only rather than killing the swarm.
    {
        use libp2p::multiaddr::Protocol;
        let ip_component = listen_addr.iter().find_map(|p| match p {
            Protocol::Ip4(_) | Protocol::Ip6(_) => Some(p),
            _ => None,
        });
        match ip_component {
            Some(ip) => {
                let mut quic_addr = Multiaddr::empty();
                quic_addr.push(ip);
                quic_addr.push(Protocol::Udp(quic_port));
                quic_addr.push(Protocol::QuicV1);
                if let Err(e) = swarm.listen_on(quic_addr.clone()) {
                    tracing::warn!("quic listen on {quic_addr} failed: {e} (continuing TCP-only)");
                }
            }
            None => {
                tracing::warn!("listen_addr has no ip component; skipping QUIC listener");
            }
        }
    }

    for addrs in dial_targets {
        if let Err(e) = dial_peer(&mut swarm, addrs) {
            tracing::warn!("initial dial failed: {e}");
        }
    }

    // Spawn discv5 alongside libp2p. As it discovers ENRs, it pushes a
    // `(PeerId, base64 ENR, Vec<Multiaddr>)` triple onto `discovered_rx`,
    // which we drain in the main select! loop: we stash the ENR keyed by
    // peer id (for the beacon API) and dial the addresses QUIC-first.
    let (discovered_tx, discovered_rx) =
        bounded::<(libp2p::PeerId, String, Vec<Multiaddr>)>(64);
    if let Err(e) = crate::discovery::spawn_discovery(
        discv5_local_enr,
        discv5_enr_key,
        udp_port,
        bootnode_enrs,
        discovered_tx,
    )
    .await
    {
        tracing::warn!("discv5 failed to start: {e} (continuing without discovery)");
    }
    // Track which peers we've already dialed via discovery so we don't
    // re-issue dial commands every time the same ENR re-surfaces.
    let mut dialed_via_discovery: std::collections::HashSet<libp2p::PeerId> =
        std::collections::HashSet::new();

    let mut topic_subs: HashMap<String, IdentTopic> = HashMap::new();
    let mut pending_status: HashMap<u64, request_response::ResponseChannel<StatusMessage>> =
        HashMap::new();
    let mut pending_ping: HashMap<u64, request_response::ResponseChannel<PingMessage>> =
        HashMap::new();
    let mut pending_goodbye: HashMap<u64, request_response::ResponseChannel<GoodbyeMessage>> =
        HashMap::new();
    let mut pending_metadata: HashMap<u64, request_response::ResponseChannel<MetaDataMessage>> =
        HashMap::new();
    let mut pending_by_range: HashMap<
        u64,
        request_response::ResponseChannel<BlocksByRangeResponse>,
    > = HashMap::new();
    let mut pending_by_root: HashMap<
        u64,
        request_response::ResponseChannel<BlocksByRootResponse>,
    > = HashMap::new();
    let mut pending_raw: HashMap<
        u64,
        (&'static str, request_response::ResponseChannel<RawRpcResponse>),
    > = HashMap::new();
    let mut next_response_id: u64 = 1;

    loop {
        tokio::select! {
            // Drain peers discovered by discv5 and dial them via libp2p.
            // Skip peers we already dialed (or that match our local id).
            disc = discovered_rx.recv() => match disc {
                Ok((peer_id, enr_b64, addrs)) => {
                    if peer_id == local_peer_id {
                        continue;
                    }
                    // Cache the ENR keyed by peer id regardless of whether
                    // we end up redialing — beacon API consumers want it
                    // surfaced for existing connections too.
                    peer_enrs.lock().insert(peer_id.to_string(), enr_b64);
                    if !dialed_via_discovery.insert(peer_id) {
                        continue;
                    }
                    let addrs_desc = addrs
                        .iter()
                        .map(|a| a.to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    if let Err(e) = dial_peer(&mut swarm, addrs) {
                        tracing::debug!("discv5-dial failed for {peer_id} ({addrs_desc}): {e}");
                    } else {
                        tracing::info!("discv5: dialing {peer_id} via [{addrs_desc}]");
                    }
                }
                Err(_) => {
                    // discovery channel closed — keep the swarm running.
                }
            },
            event = swarm.select_next_some() => match event {
                SwarmEvent::NewListenAddr { address, .. } => {
                    tracing::info!("listening on {address}");
                    listen_addrs.lock().push(address.to_string());
                }
                SwarmEvent::ConnectionEstablished { peer_id, endpoint, .. } => {
                    let direction = match endpoint {
                        ConnectedPoint::Dialer { .. } => "outbound",
                        ConnectedPoint::Listener { .. } => "inbound",
                    };
                    tracing::info!(
                        "connection established with {peer_id} ({direction}) via {}",
                        endpoint.get_remote_address()
                    );
                    connected_peers.lock().insert(peer_id.to_string(), direction);
                }
                SwarmEvent::ConnectionClosed { peer_id, num_established, cause, .. } => {
                    if num_established == 0 {
                        tracing::info!("connection closed with {peer_id} cause={cause:?}");
                        let pid_str = peer_id.to_string();
                        connected_peers.lock().remove(&pid_str);
                        // agent_version is a per-connection identify exchange
                        // result, so drop it here. ENR persists in case the
                        // same peer reconnects before discv5 re-discovers it.
                        peer_agent_versions.lock().remove(&pid_str);
                        // PR #606 scoring state is tied to the current
                        // connection (the spec ring buffer is "within the
                        // client's recent-history window") — drop it on
                        // disconnect. /eth/v1/node/peers only lists
                        // connected peers anyway, so retention buys nothing.
                        peer_scores.lock().remove(&pid_str);
                        peer_downscore_reasons.lock().remove(&pid_str);
                    }
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::Identify(identify::Event::Received {
                    peer_id,
                    info,
                    ..
                })) => {
                    tracing::debug!(
                        "identify received from {peer_id}: agent={}",
                        info.agent_version
                    );
                    peer_agent_versions
                        .lock()
                        .insert(peer_id.to_string(), info.agent_version);
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::Gossipsub(gossipsub::Event::Message {
                    propagation_source,
                    message_id,
                    message,
                })) => {
                    let topic = message.topic.to_string();
                    // Decompress before handing to Python so consensoor sees the
                    // raw SSZ-encoded payload exactly the way it would have via
                    // py-libp2p.
                    let data = match gossip::snappy_decompress(&message.data) {
                        Ok(d) => d,
                        Err(e) => {
                            tracing::warn!("dropping gossip msg from {propagation_source}: snappy decompress failed: {e}");
                            continue;
                        }
                    };
                    let _ = msg_tx
                        .send(GossipMessage {
                            topic,
                            data,
                            from_peer: propagation_source.to_string(),
                            message_id: message_id.0.into(),
                        })
                        .await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::Status(rr_event)) => {
                    use request_response::{Event as RrEvent, Message as RrMessage};
                    match rr_event {
                        RrEvent::Message { peer, message, .. } => match message {
                            RrMessage::Request { request, channel, .. } => {
                                // Auto-respond from the Python-pushed snapshot so the
                                // GIL is never on the critical path of a Status reply.
                                let cached = cached_status.lock().clone();
                                match cached {
                                    Some(msg) => {
                                        if swarm
                                            .behaviour_mut()
                                            .status
                                            .send_response(channel, msg)
                                            .is_err()
                                        {
                                            tracing::warn!(
                                                "auto-respond status: send_response failed for {peer}"
                                            );
                                        }
                                    }
                                    None => {
                                        // No snapshot installed yet — fall back to the
                                        // Python responder (next_status / answer_status).
                                        let id = next_response_id;
                                        next_response_id = next_response_id.wrapping_add(1);
                                        pending_status.insert(id, channel);
                                        let _ = status_tx
                                            .send(StatusEvent {
                                                peer: peer.to_string(),
                                                kind: format!("request:{id}"),
                                                message: Some(request),
                                                error: None,
                                            })
                                            .await;
                                    }
                                }
                            }
                            RrMessage::Response { response, .. } => {
                                let _ = status_tx
                                    .send(StatusEvent {
                                        peer: peer.to_string(),
                                        kind: "response".into(),
                                        message: Some(response),
                                        error: None,
                                    })
                                    .await;
                            }
                        },
                        RrEvent::OutboundFailure { peer, error, .. } => {
                            let _ = status_tx
                                .send(StatusEvent {
                                    peer: peer.to_string(),
                                    kind: "failure".into(),
                                    message: None,
                                    error: Some(format!("{error}")),
                                })
                                .await;
                        }
                        RrEvent::InboundFailure { peer, error, .. } => {
                            let _ = status_tx
                                .send(StatusEvent {
                                    peer: peer.to_string(),
                                    kind: "failure".into(),
                                    message: None,
                                    error: Some(format!("{error}")),
                                })
                                .await;
                        }
                        RrEvent::ResponseSent { .. } => {}
                    }
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::Eth2Ping(rr_event)) => {
                    handle_symmetric_rpc_event(
                        rr_event,
                        &ping_tx,
                        &mut pending_ping,
                        &mut next_response_id,
                        |peer, kind, msg, err| PingEvent { peer, kind, message: msg, error: err },
                    ).await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::Goodbye(rr_event)) => {
                    handle_symmetric_rpc_event(
                        rr_event,
                        &goodbye_tx,
                        &mut pending_goodbye,
                        &mut next_response_id,
                        |peer, kind, msg, err| GoodbyeEvent { peer, kind, message: msg, error: err },
                    ).await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::Metadata(rr_event)) => {
                    handle_metadata_event(
                        rr_event,
                        &metadata_tx,
                        &mut pending_metadata,
                        &mut next_response_id,
                    ).await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::BlocksByRange(rr_event)) => {
                    handle_blocks_by_range_event(
                        rr_event,
                        &by_range_tx,
                        &mut pending_by_range,
                        &mut next_response_id,
                    ).await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::BlocksByRoot(rr_event)) => {
                    handle_blocks_by_root_event(
                        rr_event,
                        &by_root_tx,
                        &mut pending_by_root,
                        &mut next_response_id,
                    ).await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::EnvelopesByRoot(rr_event)) => {
                    handle_raw_rpc_event(
                        rr_event,
                        raw_rpc::PROTO_ENVELOPES_BY_ROOT,
                        &raw_tx,
                        &mut pending_raw,
                        &mut next_response_id,
                    ).await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::ColumnsByRoot(rr_event)) => {
                    handle_raw_rpc_event(
                        rr_event,
                        raw_rpc::PROTO_COLUMNS_BY_ROOT,
                        &raw_tx,
                        &mut pending_raw,
                        &mut next_response_id,
                    ).await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::ColumnsByRange(rr_event)) => {
                    handle_raw_rpc_event(
                        rr_event,
                        raw_rpc::PROTO_COLUMNS_BY_RANGE,
                        &raw_tx,
                        &mut pending_raw,
                        &mut next_response_id,
                    ).await;
                }
                SwarmEvent::Behaviour(Eth2BehaviourEvent::InclusionListsByIndices(rr_event)) => {
                    handle_raw_rpc_event(
                        rr_event,
                        raw_rpc::PROTO_INCLUSION_LISTS_BY_INDICES,
                        &raw_tx,
                        &mut pending_raw,
                        &mut next_response_id,
                    ).await;
                }
                _ => {}
            },
            cmd = cmd_rx.recv() => match cmd {
                Ok(Command::Subscribe(topic)) => {
                    let t = IdentTopic::new(&topic);
                    if let Err(e) = swarm.behaviour_mut().gossipsub.subscribe(&t) {
                        tracing::warn!("subscribe failed: {e}");
                    }
                    topic_subs.insert(topic, t);
                }
                Ok(Command::Publish { topic, data }) => {
                    let t = topic_subs
                        .entry(topic.clone())
                        .or_insert_with(|| IdentTopic::new(&topic))
                        .clone();
                    let compressed = match gossip::snappy_compress(&data) {
                        Ok(c) => c,
                        Err(e) => {
                            tracing::warn!("publish snappy compress failed: {e}");
                            continue;
                        }
                    };
                    if let Err(e) = swarm.behaviour_mut().gossipsub.publish(t, compressed) {
                        // `Duplicate` is benign — we already gossiped this exact
                        // message (same SHA-256 message id) within the dedup
                        // window, so libp2p declined to re-broadcast. In the
                        // proposer path we republish the local block alongside
                        // the gossip mesh receipt, which hits this every slot.
                        // Demote to debug so it doesn't drown real failures.
                        match e {
                            libp2p::gossipsub::PublishError::Duplicate => {
                                tracing::debug!("publish skipped (duplicate)");
                            }
                            _ => tracing::warn!("publish failed: {e}"),
                        }
                    }
                }
                Ok(Command::Dial(addrs)) => {
                    if let Err(e) = dial_peer(&mut swarm, addrs) {
                        tracing::warn!("dial failed: {e}");
                    }
                }
                Ok(Command::SendStatus { peer, status }) => {
                    match peer.parse::<libp2p::PeerId>() {
                        Ok(peer_id) => {
                            let _ = swarm.behaviour_mut().status.send_request(&peer_id, status);
                        }
                        Err(e) => tracing::warn!("send_status: bad peer id {peer}: {e}"),
                    }
                }
                Ok(Command::AnswerStatus { id, status }) => {
                    if let Some(channel) = pending_status.remove(&id) {
                        if swarm.behaviour_mut().status.send_response(channel, status).is_err() {
                            tracing::warn!("answer_status: channel dropped for id {id}");
                        }
                    } else {
                        tracing::warn!("answer_status: no pending status request id {id}");
                    }
                }
                Ok(Command::SendPing { peer, ping }) => {
                    match peer.parse::<libp2p::PeerId>() {
                        Ok(peer_id) => {
                            let _ = swarm.behaviour_mut().eth2_ping.send_request(&peer_id, ping);
                        }
                        Err(e) => tracing::warn!("send_ping: bad peer id {peer}: {e}"),
                    }
                }
                Ok(Command::AnswerPing { id, pong }) => {
                    if let Some(channel) = pending_ping.remove(&id) {
                        if swarm.behaviour_mut().eth2_ping.send_response(channel, pong).is_err() {
                            tracing::warn!("answer_ping: channel dropped for id {id}");
                        }
                    } else {
                        tracing::warn!("answer_ping: no pending ping request id {id}");
                    }
                }
                Ok(Command::SendGoodbye { peer, goodbye }) => {
                    match peer.parse::<libp2p::PeerId>() {
                        Ok(peer_id) => {
                            let _ = swarm.behaviour_mut().goodbye.send_request(&peer_id, goodbye);
                        }
                        Err(e) => tracing::warn!("send_goodbye: bad peer id {peer}: {e}"),
                    }
                }
                Ok(Command::AnswerGoodbye { id, goodbye }) => {
                    if let Some(channel) = pending_goodbye.remove(&id) {
                        if swarm.behaviour_mut().goodbye.send_response(channel, goodbye).is_err() {
                            tracing::warn!("answer_goodbye: channel dropped for id {id}");
                        }
                    } else {
                        tracing::warn!("answer_goodbye: no pending goodbye request id {id}");
                    }
                }
                Ok(Command::RequestMetadata { peer }) => {
                    match peer.parse::<libp2p::PeerId>() {
                        Ok(peer_id) => {
                            let _ = swarm.behaviour_mut().metadata.send_request(&peer_id, MetaDataRequest);
                        }
                        Err(e) => tracing::warn!("request_metadata: bad peer id {peer}: {e}"),
                    }
                }
                Ok(Command::AnswerMetadata { id, metadata }) => {
                    if let Some(channel) = pending_metadata.remove(&id) {
                        if swarm.behaviour_mut().metadata.send_response(channel, metadata).is_err() {
                            tracing::warn!("answer_metadata: channel dropped for id {id}");
                        }
                    } else {
                        tracing::warn!("answer_metadata: no pending metadata request id {id}");
                    }
                }
                Ok(Command::RequestBlocksByRange { peer, request }) => {
                    match peer.parse::<libp2p::PeerId>() {
                        Ok(peer_id) => {
                            let _ = swarm.behaviour_mut().blocks_by_range.send_request(&peer_id, request);
                        }
                        Err(e) => tracing::warn!("request_blocks_by_range: bad peer id {peer}: {e}"),
                    }
                }
                Ok(Command::AnswerBlocksByRange { id, response }) => {
                    if let Some(channel) = pending_by_range.remove(&id) {
                        if swarm.behaviour_mut().blocks_by_range.send_response(channel, response).is_err() {
                            tracing::warn!("answer_blocks_by_range: channel dropped for id {id}");
                        }
                    } else {
                        tracing::warn!("answer_blocks_by_range: no pending request id {id}");
                    }
                }
                Ok(Command::RequestBlocksByRoot { peer, request }) => {
                    match peer.parse::<libp2p::PeerId>() {
                        Ok(peer_id) => {
                            let _ = swarm.behaviour_mut().blocks_by_root.send_request(&peer_id, request);
                        }
                        Err(e) => tracing::warn!("request_blocks_by_root: bad peer id {peer}: {e}"),
                    }
                }
                Ok(Command::AnswerBlocksByRoot { id, response }) => {
                    if let Some(channel) = pending_by_root.remove(&id) {
                        if swarm.behaviour_mut().blocks_by_root.send_response(channel, response).is_err() {
                            tracing::warn!("answer_blocks_by_root: channel dropped for id {id}");
                        }
                    } else {
                        tracing::warn!("answer_blocks_by_root: no pending request id {id}");
                    }
                }
                Ok(Command::RequestRaw { peer, request }) => {
                    match peer.parse::<libp2p::PeerId>() {
                        Ok(peer_id) => {
                            let b = swarm.behaviour_mut();
                            match request.protocol.as_str() {
                                raw_rpc::PROTO_ENVELOPES_BY_ROOT => { let _ = b.envelopes_by_root.send_request(&peer_id, request); }
                                raw_rpc::PROTO_COLUMNS_BY_ROOT => { let _ = b.columns_by_root.send_request(&peer_id, request); }
                                raw_rpc::PROTO_COLUMNS_BY_RANGE => { let _ = b.columns_by_range.send_request(&peer_id, request); }
                                raw_rpc::PROTO_INCLUSION_LISTS_BY_INDICES => { let _ = b.inclusion_lists_by_indices.send_request(&peer_id, request); }
                                other => tracing::warn!("request_raw_rpc: unknown protocol {other}"),
                            }
                        }
                        Err(e) => tracing::warn!("request_raw_rpc: bad peer id {peer}: {e}"),
                    }
                }
                Ok(Command::AnswerRaw { id, response }) => {
                    if let Some((protocol, channel)) = pending_raw.remove(&id) {
                        let b = swarm.behaviour_mut();
                        let sent = match protocol {
                            raw_rpc::PROTO_ENVELOPES_BY_ROOT => b.envelopes_by_root.send_response(channel, response).is_ok(),
                            raw_rpc::PROTO_COLUMNS_BY_ROOT => b.columns_by_root.send_response(channel, response).is_ok(),
                            raw_rpc::PROTO_COLUMNS_BY_RANGE => b.columns_by_range.send_response(channel, response).is_ok(),
                            raw_rpc::PROTO_INCLUSION_LISTS_BY_INDICES => b.inclusion_lists_by_indices.send_response(channel, response).is_ok(),
                            _ => false,
                        };
                        if !sent {
                            tracing::warn!("answer_raw_rpc: channel dropped for id {id}");
                        }
                    } else {
                        tracing::warn!("answer_raw_rpc: no pending request id {id}");
                    }
                }
                Ok(Command::Shutdown) => break,
                Err(_) => break,
            }
        }
    }

    Ok(())
}

/// Handle a symmetric RPC event (Req == Resp). Used for status, ping, goodbye.
async fn handle_symmetric_rpc_event<M, EvT, Mk>(
    ev: request_response::Event<M, M>,
    tx: &Sender<EvT>,
    pending: &mut HashMap<u64, request_response::ResponseChannel<M>>,
    next_id: &mut u64,
    make_event: Mk,
) where
    M: Clone + std::fmt::Debug,
    EvT: Send,
    Mk: Fn(String, String, Option<M>, Option<String>) -> EvT,
{
    use request_response::Event;
    use request_response::Message;
    match ev {
        Event::Message { peer, message, .. } => match message {
            Message::Request {
                request, channel, ..
            } => {
                let id = *next_id;
                *next_id = next_id.wrapping_add(1);
                pending.insert(id, channel);
                let _ = tx
                    .send(make_event(
                        peer.to_string(),
                        format!("request:{id}"),
                        Some(request),
                        None,
                    ))
                    .await;
            }
            Message::Response { response, .. } => {
                let _ = tx
                    .send(make_event(
                        peer.to_string(),
                        "response".into(),
                        Some(response),
                        None,
                    ))
                    .await;
            }
        },
        Event::OutboundFailure { peer, error, .. } => {
            let _ = tx
                .send(make_event(
                    peer.to_string(),
                    "failure".into(),
                    None,
                    Some(format!("{error}")),
                ))
                .await;
        }
        Event::InboundFailure { peer, error, .. } => {
            let _ = tx
                .send(make_event(
                    peer.to_string(),
                    "failure".into(),
                    None,
                    Some(format!("{error}")),
                ))
                .await;
        }
        Event::ResponseSent { .. } => {}
    }
}

async fn handle_blocks_by_root_event(
    ev: request_response::Event<BlocksByRootRequest, BlocksByRootResponse>,
    tx: &Sender<BlocksByRootEvent>,
    pending: &mut HashMap<u64, request_response::ResponseChannel<BlocksByRootResponse>>,
    next_id: &mut u64,
) {
    use request_response::Event;
    use request_response::Message;
    match ev {
        Event::Message { peer, message, .. } => match message {
            Message::Request {
                request, channel, ..
            } => {
                let id = *next_id;
                *next_id = next_id.wrapping_add(1);
                pending.insert(id, channel);
                let _ = tx
                    .send(BlocksByRootEvent {
                        peer: peer.to_string(),
                        kind: format!("request:{id}"),
                        request: Some(request),
                        response: None,
                        error: None,
                    })
                    .await;
            }
            Message::Response { response, .. } => {
                let _ = tx
                    .send(BlocksByRootEvent {
                        peer: peer.to_string(),
                        kind: "response".into(),
                        request: None,
                        response: Some(response),
                        error: None,
                    })
                    .await;
            }
        },
        Event::OutboundFailure { peer, error, .. } => {
            let _ = tx
                .send(BlocksByRootEvent {
                    peer: peer.to_string(),
                    kind: "failure".into(),
                    request: None,
                    response: None,
                    error: Some(format!("{error}")),
                })
                .await;
        }
        Event::InboundFailure { peer, error, .. } => {
            let _ = tx
                .send(BlocksByRootEvent {
                    peer: peer.to_string(),
                    kind: "failure".into(),
                    request: None,
                    response: None,
                    error: Some(format!("{error}")),
                })
                .await;
        }
        Event::ResponseSent { .. } => {}
    }
}

async fn handle_blocks_by_range_event(
    ev: request_response::Event<BlocksByRangeRequest, BlocksByRangeResponse>,
    tx: &Sender<BlocksByRangeEvent>,
    pending: &mut HashMap<u64, request_response::ResponseChannel<BlocksByRangeResponse>>,
    next_id: &mut u64,
) {
    use request_response::Event;
    use request_response::Message;
    match ev {
        Event::Message { peer, message, .. } => match message {
            Message::Request {
                request, channel, ..
            } => {
                let id = *next_id;
                *next_id = next_id.wrapping_add(1);
                pending.insert(id, channel);
                let _ = tx
                    .send(BlocksByRangeEvent {
                        peer: peer.to_string(),
                        kind: format!("request:{id}"),
                        request: Some(request),
                        response: None,
                        error: None,
                    })
                    .await;
            }
            Message::Response { response, .. } => {
                let _ = tx
                    .send(BlocksByRangeEvent {
                        peer: peer.to_string(),
                        kind: "response".into(),
                        request: None,
                        response: Some(response),
                        error: None,
                    })
                    .await;
            }
        },
        Event::OutboundFailure { peer, error, .. } => {
            let _ = tx
                .send(BlocksByRangeEvent {
                    peer: peer.to_string(),
                    kind: "failure".into(),
                    request: None,
                    response: None,
                    error: Some(format!("{error}")),
                })
                .await;
        }
        Event::InboundFailure { peer, error, .. } => {
            let _ = tx
                .send(BlocksByRangeEvent {
                    peer: peer.to_string(),
                    kind: "failure".into(),
                    request: None,
                    response: None,
                    error: Some(format!("{error}")),
                })
                .await;
        }
        Event::ResponseSent { .. } => {}
    }
}

async fn handle_metadata_event(
    ev: request_response::Event<MetaDataRequest, MetaDataMessage>,
    metadata_tx: &Sender<MetadataEvent>,
    pending: &mut HashMap<u64, request_response::ResponseChannel<MetaDataMessage>>,
    next_id: &mut u64,
) {
    use request_response::Event;
    use request_response::Message;
    match ev {
        Event::Message { peer, message, .. } => match message {
            Message::Request { channel, .. } => {
                let id = *next_id;
                *next_id = next_id.wrapping_add(1);
                pending.insert(id, channel);
                let _ = metadata_tx
                    .send(MetadataEvent {
                        peer: peer.to_string(),
                        kind: format!("request:{id}"),
                        message: None,
                        error: None,
                    })
                    .await;
            }
            Message::Response { response, .. } => {
                let _ = metadata_tx
                    .send(MetadataEvent {
                        peer: peer.to_string(),
                        kind: "response".into(),
                        message: Some(response),
                        error: None,
                    })
                    .await;
            }
        },
        Event::OutboundFailure { peer, error, .. } => {
            let _ = metadata_tx
                .send(MetadataEvent {
                    peer: peer.to_string(),
                    kind: "failure".into(),
                    message: None,
                    error: Some(format!("{error}")),
                })
                .await;
        }
        Event::InboundFailure { peer, error, .. } => {
            let _ = metadata_tx
                .send(MetadataEvent {
                    peer: peer.to_string(),
                    kind: "failure".into(),
                    message: None,
                    error: Some(format!("{error}")),
                })
                .await;
        }
        Event::ResponseSent { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_enr_advertises_quic_port() {
        let key = enr::CombinedKey::generate_secp256k1();
        let cfg = NetworkConfig::new(
            "/ip4/0.0.0.0/tcp/9000".to_string(),
            None,
            Vec::new(),
            vec![0u8; 4],
            None,
            64,
            ETH2_AGENT_VERSION.to_string(),
            vec![0u8; 4],
            u64::MAX,
            vec![0u8; 8],
            vec![0u8; 1],
            4,
            Some("192.0.2.7".to_string()),
            None,
        );
        let enr = build_local_enr(&key, &cfg, 9000, 9001, 1).unwrap();
        assert_eq!(enr.tcp4(), Some(9000));
        assert_eq!(enr.udp4(), Some(9000));
        assert_eq!(
            enr.get_decodable::<u16>("quic").and_then(Result::ok),
            Some(9001)
        );
        // v4-only external ip → no quic6 field
        assert!(enr.get_decodable::<u16>("quic6").is_none());
    }
}

async fn handle_raw_rpc_event(
    ev: request_response::Event<RawRpcRequest, RawRpcResponse>,
    protocol: &'static str,
    tx: &Sender<RawRpcEvent>,
    pending: &mut HashMap<u64, (&'static str, request_response::ResponseChannel<RawRpcResponse>)>,
    next_id: &mut u64,
) {
    use request_response::Event;
    use request_response::Message;
    let mk = |peer: String, kind: String, request, response, error| RawRpcEvent {
        peer,
        protocol: protocol.to_string(),
        kind,
        request,
        response,
        error,
    };
    match ev {
        Event::Message { peer, message, .. } => match message {
            Message::Request { request, channel, .. } => {
                let id = *next_id;
                *next_id = next_id.wrapping_add(1);
                pending.insert(id, (protocol, channel));
                let _ = tx
                    .send(mk(peer.to_string(), format!("request:{id}"), Some(request), None, None))
                    .await;
            }
            Message::Response { response, .. } => {
                let _ = tx
                    .send(mk(peer.to_string(), "response".into(), None, Some(response), None))
                    .await;
            }
        },
        Event::OutboundFailure { peer, error, .. } => {
            let _ = tx
                .send(mk(peer.to_string(), "failure".into(), None, None, Some(format!("{error}"))))
                .await;
        }
        Event::InboundFailure { peer, error, .. } => {
            let _ = tx
                .send(mk(peer.to_string(), "failure".into(), None, None, Some(format!("{error}"))))
                .await;
        }
        Event::ResponseSent { .. } => {}
    }
}
