"""Stops the usage statistics that the MediaPipe library sends to Google. macOS only.

This app never needs the internet. MediaPipe sends its statistics with NSURLSession, so in this process
the calls that make a session return nothing, and each later call on it does nothing."""
import ctypes
import ctypes.util
import sys

_keep = []


def stay_offline():
    """Returns True when the statistics are blocked."""
    if sys.platform != 'darwin': return False
    if _keep: return True
    ctypes.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
    objc = ctypes.CDLL(ctypes.util.find_library('objc')); P = ctypes.c_void_p
    for f, a in (('objc_getClass', [ctypes.c_char_p]), ('sel_registerName', [ctypes.c_char_p]), ('class_getClassMethod', [P, P]), ('method_setImplementation', [P, P])):
        getattr(objc, f).restype = P; getattr(objc, f).argtypes = a
    nothing = ctypes.CFUNCTYPE(P, P, P, P, P, P)(lambda *a: None); cls = objc.objc_getClass(b'NSURLSession')
    for name in (b'sharedSession', b'sessionWithConfiguration:', b'sessionWithConfiguration:delegate:delegateQueue:'):
        m = objc.class_getClassMethod(cls, objc.sel_registerName(name))
        if m: objc.method_setImplementation(m, ctypes.cast(nothing, P))
    _keep.append(nothing)
    return True
