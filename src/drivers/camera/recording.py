"""Metadata of the synchronized camera pair."""
import numpy as np


def camera_metadata(capture):
    p = capture.pipeline.get_camera_param()
    intrinsic = lambda x: {k: float(getattr(x,k)) for k in ('fx','fy','cx','cy','width','height')}
    distortion = lambda x: {k: float(getattr(x,k)) for k in ('k1','k2','k3','k4','k5','k6','p1','p2')}
    return dict(**capture.report, rgb_intrinsic=intrinsic(p.rgb_intrinsic),
                depth_intrinsic=intrinsic(p.depth_intrinsic), rgb_distortion=distortion(p.rgb_distortion),
                depth_distortion=distortion(p.depth_distortion),
                depth_to_rgb=dict(rotation=np.asarray(p.transform.rot).reshape(3,3).tolist(),
                                  translation_mm=np.asarray(p.transform.transform).reshape(3).tolist()),
                color_encoding='camera-native MJPG saved unchanged as JPEG; other formats saved as PNG',
                depth_encoding='lossless uint16 PNG; multiply by per-frame depth_scale_mm for millimeters')
