
"""Read-only HAND-E Modbus RTU communication check; never activates or moves it.

Only FC04, registers 0x07D0..0x07D2, is sent. No robot SDK is imported.
"""

FAULTS = {
    0x00: 'no fault',
    0x05: 'action delayed until activation completes',
    0x07: 'activation required',
    0x08: 'overtemperature',
    0x09: 'communication timeout',
    0x0A: 'undervoltage',
    0x0B: 'automatic release in progress',
    0x0C: 'internal fault',
    0x0D: 'activation fault',
    0x0E: 'overcurrent',
    0x0F: 'automatic release completed',
}


def crc16(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc.to_bytes(2, 'little')


def status_request(slave_id):
    if not 1 <= slave_id <= 247:
        raise ValueError('slave ID must be between 1 and 247; broadcast is not allowed')
    payload = bytes((slave_id, 0x04, 0x07, 0xD0, 0x00, 0x03))
    return payload + crc16(payload)


def decode_response(response, slave_id):
    if len(response) < 5:
        raise ValueError(f'incomplete response: {response.hex(" ")}')
    if crc16(response[:-2]) != response[-2:]:
        raise ValueError(f'CRC mismatch: {response.hex(" ")}')
    if response[0] != slave_id:
        raise ValueError(f'unexpected slave ID: {response[0]}')
    if response[1] == 0x84:
        raise ValueError(f'Modbus exception: 0x{response[2]:02x}')
    if len(response) != 11 or response[1:3] != b'\x04\x06':
        raise ValueError(f'expected FC04 and three registers: {response.hex(" ")}')
    status, reserved, fault_byte, requested, position, current = response[3:9]
    activation = status & 1
    go_to = (status >> 3) & 1
    state = (status >> 4) & 3
    obj = (status >> 6) & 3
    fault = fault_byte & 15
    return dict(gACT=activation, gGTO=go_to, gSTA=state, gOBJ=obj, gFLT=fault,
                activation_state={0: 'reset / not activated', 1: 'activating',
                                  2: 'reserved', 3: 'activation completed'}[state],
                object_status_valid=bool(go_to), fault=FAULTS.get(fault, 'unknown fault'),
                fault_byte=fault_byte, requested_position_raw=requested,
                position_raw=position, motor_current_raw=current,
                motor_current_ma_approx=current * 10,
                ready=bool(activation and state == 3 and fault == 0),
                raw_status_bytes=response[3:9].hex(' '))
