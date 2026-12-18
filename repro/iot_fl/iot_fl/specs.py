"""Per-dataset column roles.

Every raw column must have exactly one role. `preprocess.check_coverage` refuses a file whose header does not match
the spec, so a column cannot slip through unassigned.

Roles:
- drop[reason]: removed in step 3. The reasons are recorded in the manifest.
- numeric: must already be numeric when read.
- numeric_parse: text column holding numbers; placeholders -> 0, hex ('0x..') allowed, anything else is an error.
- indicator: text column -> 0/1 (placeholder -> 0, any other value -> 1).
- categorical: one-hot after the split, vocabulary fitted on train. With `categorical_missing_level`, missing is its own
  level; otherwise a missing value gives an all-zero row.
- numeric_missing: numeric with NaN -> impute 0 and add a 0/1 `<col>__missing` indicator.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: str                   # relative to the datasets root (repro/datasets)
    sha256: str
    label_col: str              # multiclass label
    binary_col: str
    normal_label: str
    expected_raw_rows: int
    expected_exact_dupes: int
    read_kwargs: dict = field(default_factory=dict)
    drop: dict = field(default_factory=dict)
    absent_ok: tuple = ()       # columns the plan drops that this file does not have (asserted absent)
    placeholders: tuple = ()    # text values meaning "missing" in numeric_parse / indicator / categorical columns
    numeric: tuple = ()
    numeric_parse: tuple = ()
    indicator: tuple = ()
    categorical: tuple = ()
    categorical_missing_level: bool = False
    numeric_missing: tuple = ()


_EDGE_DROP = {
    'time': ('frame.time',),
    'ip': ('ip.src_host', 'ip.dst_host', 'arp.src.proto_ipv4', 'arp.dst.proto_ipv4'),
    'free_text': ('http.file_data', 'http.request.uri.query', 'http.request.full_uri', 'tcp.options', 'tcp.payload',
                  'mqtt.msg', 'http.referer', 'http.request.version'),
    'mixed_content': ('dns.qry.name.len',),
    'port': ('tcp.srcport', 'tcp.dstport', 'udp.port'),
    'identifier': ('icmp.checksum', 'tcp.checksum', 'tcp.seq', 'tcp.ack', 'tcp.ack_raw', 'udp.stream',
                   'icmp.transmit_timestamp'),
}
# Includes the columns that are constant in the ML file; they are dropped by the train-constant rule (step 5), not
# hard-coded, so the DNN file (where fewer are constant) uses the same spec.
_EDGE_NUMERIC = (
    'arp.opcode', 'arp.hw.size', 'icmp.seq_le', 'icmp.unused', 'http.content_length', 'http.response', 'http.tls_port',
    'tcp.connection.fin', 'tcp.connection.rst', 'tcp.connection.syn', 'tcp.connection.synack', 'tcp.flags',
    'tcp.flags.ack', 'tcp.len', 'udp.time_delta', 'dns.qry.name', 'dns.qry.qu', 'dns.qry.type', 'dns.retransmission',
    'dns.retransmit_request', 'dns.retransmit_request_in', 'mqtt.conflag.cleansess', 'mqtt.conflags', 'mqtt.hdrflags',
    'mqtt.len', 'mqtt.msg_decoded_as', 'mqtt.msgtype', 'mqtt.proto_len', 'mqtt.topic_len', 'mqtt.ver', 'mbtcp.len',
    'mbtcp.trans_id', 'mbtcp.unit_id',
)
_EDGE_COMMON = dict(
    label_col='Attack_type', binary_col='Attack_label', normal_label='Normal',
    read_kwargs=dict(low_memory=False), drop=_EDGE_DROP, placeholders=('0', '0.0'),
    numeric=_EDGE_NUMERIC, numeric_parse=('mqtt.conack.flags',), indicator=('mqtt.protoname', 'mqtt.topic'),
    categorical=('http.request.method',), categorical_missing_level=False,
)
_EDGE_DIR = 'raw/edge-iiotset/Edge-IIoTset dataset/Selected dataset for ML and DL/'

EDGE_ML = DatasetSpec(
    name='edge-ml', path=_EDGE_DIR + 'ML-EdgeIIoT-dataset.csv',
    sha256='53101fad091af20bee815860962a5016b802ee45d456a141042f6183094c3c1a',
    expected_raw_rows=157800, expected_exact_dupes=814, **_EDGE_COMMON)

EDGE_DNN = DatasetSpec(  # robustness check only; not part of the main setting
    name='edge-dnn', path=_EDGE_DIR + 'DNN-EdgeIIoT-dataset.csv',
    sha256='1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7',
    expected_raw_rows=2219201, expected_exact_dupes=815, **_EDGE_COMMON)

TON_IOT = DatasetSpec(
    name='ton-iot', path='raw/ton-iot/train_test_network.csv',
    sha256='26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974',
    label_col='type', binary_col='label', normal_label='normal',
    expected_raw_rows=211043, expected_exact_dupes=20569,
    read_kwargs=dict(low_memory=False, na_values=['-'], keep_default_na=False),
    drop={
        'ip': ('src_ip', 'dst_ip'),
        'port': ('src_port', 'dst_port'),
        'free_text': ('dns_query', 'http_uri', 'http_user_agent'),
    },
    absent_ok=('ts',),
    numeric=('duration', 'src_bytes', 'dst_bytes', 'missed_bytes', 'src_pkts', 'src_ip_bytes', 'dst_pkts',
             'dst_ip_bytes', 'dns_qclass', 'dns_qtype', 'dns_rcode', 'http_request_body_len',
             'http_response_body_len', 'http_status_code'),
    categorical=('proto', 'service', 'conn_state', 'dns_AA', 'dns_RD', 'dns_RA', 'dns_rejected', 'ssl_version',
                 'ssl_cipher', 'ssl_resumed', 'ssl_established', 'ssl_subject', 'ssl_issuer', 'http_method',
                 'http_orig_mime_types', 'http_resp_mime_types', 'weird_name', 'weird_notice'),
    categorical_missing_level=True,
    numeric_missing=('http_trans_depth', 'http_version', 'weird_addl'),
)

SPECS = {s.name: s for s in (EDGE_ML, EDGE_DNN, TON_IOT)}
