"""Telemetry faults shared by motion supervision and the device adapter."""


class TelemetryError(RuntimeError):
    def __init__(self, message, diagnostics):
        self.diagnostics = diagnostics
        age = diagnostics['status_age_ms']
        received = diagnostics['last_receive_age_ms']
        super().__init__(f'{message}; status_age_ms={age}, last_receive_age_ms={received}, '
                         f'pending_json_bytes={diagnostics["pending_json_bytes"]}, '
                         f'poll_gap_ms={diagnostics["poll_gap_ms"]:.3f}')
