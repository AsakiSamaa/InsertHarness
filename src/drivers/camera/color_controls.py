"""Per-serial RGB profiles shared by preview, exposure tuning and recording."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyorbbecsdk as ob

from src.drivers.camera.device_ids import COLLECTION_CAMERA_SERIALS

PROFILE = Path(__file__).resolve().parents[3] / "config/cameras/calibration" / "wrist_color_lock.json"
EXTERNAL_PROFILE = PROFILE.with_name("external_color_lock.json")
AE = ob.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL
RGB_PROPERTIES = {"exposure": ob.OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT,
                  "gain": ob.OBPropertyID.OB_PROP_COLOR_GAIN_INT}


def profile_path(serial):
    external, wrist = COLLECTION_CAMERA_SERIALS
    return {external: EXTERNAL_PROFILE, wrist: PROFILE}.get(serial)


def exposure_range(device, key):
    bounds = device.get_int_property_range(RGB_PROPERTIES[key])
    return range(bounds.min, bounds.max + 1, max(1, bounds.step))


def read_exposure(device):
    return dict(auto_exposure=device.get_bool_property(AE),
                **{k: device.get_int_property(prop) for k, prop in RGB_PROPERTIES.items()})


def set_exposure(device, values):
    """Apply only AE, exposure and gain. Leave the camera's white balance alone."""
    requested = {k: int(values[k]) for k in RGB_PROPERTIES}
    for key, value in requested.items():
        if value not in exposure_range(device, key):
            raise ValueError(f'{key}={value} 超出相机范围或不符合步长')
    device.set_bool_property(AE, False)
    for key, prop in RGB_PROPERTIES.items():
        device.set_int_property(prop, requested[key])
    got = read_exposure(device)
    if got != dict(auto_exposure=False, **requested):
        raise RuntimeError(f'曝光参数回读不一致，申请 {requested}，实测 {got}')
    return got


def read_color_controls(device):
    names = {"auto_exposure": "OB_PROP_COLOR_AUTO_EXPOSURE_BOOL",
             "exposure": "OB_PROP_COLOR_EXPOSURE_INT", "gain": "OB_PROP_COLOR_GAIN_INT",
             "auto_white_balance": "OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL",
             "white_balance": "OB_PROP_COLOR_WHITE_BALANCE_INT"}
    return {k: (device.get_bool_property(getattr(ob.OBPropertyID,n)) if n.endswith("BOOL")
                else device.get_int_property(getattr(ob.OBPropertyID,n))) for k,n in names.items()}


def set_manual_color(device, values):
    for key,name in [("exposure","EXPOSURE"),("gain","GAIN"),("white_balance","WHITE_BALANCE")]:
        prop = getattr(ob.OBPropertyID,"OB_PROP_COLOR_"+name+"_INT")
        bounds = device.get_int_property_range(prop)
        if not bounds.min <= int(values[key]) <= bounds.max:
            raise ValueError(f'{key}={values[key]} outside camera range [{bounds.min}, {bounds.max}]')
    device.set_bool_property(ob.OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, False)
    device.set_bool_property(ob.OBPropertyID.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, False)
    for key,name in [("exposure","EXPOSURE"),("gain","GAIN"),("white_balance","WHITE_BALANCE")]:
        device.set_int_property(getattr(ob.OBPropertyID,"OB_PROP_COLOR_"+name+"_INT"),int(values[key]))
    got = read_color_controls(device)
    if got["auto_exposure"] or got["auto_white_balance"] or any(got[k]!=int(values[k]) for k in ("exposure","gain","white_balance")):
        raise RuntimeError(f"manual camera controls readback mismatch: {got}")
    return got


def saved_color_controls(device):
    serial = device.get_device_info().get_serial_number()
    path = profile_path(serial)
    if path is None or not path.exists():
        return None
    profile = json.loads(path.read_text())
    if serial != profile["serial"]:
        raise ValueError(f'{path.name} 与相机序列号 {serial} 不匹配')
    return profile["values"]


def apply_saved_color_controls(device):
    values = saved_color_controls(device)
    if values is None:
        return None
    if 'white_balance' in values:
        return set_manual_color(device, values)
    return set_exposure(device, values)


def _replace(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def save_exposures(readbacks):
    """Validate the complete pair before changing either profile."""
    if set(readbacks) != set(COLLECTION_CAMERA_SERIALS):
        raise ValueError('需要外部和腕部相机各一组读数')
    previous, updates = {}, {}
    for serial, got in readbacks.items():
        path = profile_path(serial)
        previous[path] = path.read_bytes() if path.exists() else None
        profile = json.loads(previous[path]) if previous[path] is not None else dict(serial=serial, values={})
        if profile['serial'] != serial or got['auto_exposure']:
            raise ValueError(f'{serial} 序列号不符或自动曝光仍开启')
        profile['values'].update(auto_exposure=False, **{k: int(got[k]) for k in RGB_PROPERTIES})
        profile.update(source='RGB exposure and gain verified by SDK readback', sdk_integer_units=True)
        updates[path] = (json.dumps(profile, indent=2, ensure_ascii=False) + '\n').encode()
    written = []
    try:
        for path, data in updates.items():
            _replace(path, data)
            written.append(path)
    except OSError:
        for path in written:
            if previous[path] is None:
                path.unlink(missing_ok=True)
            else:
                _replace(path, previous[path])
        raise
