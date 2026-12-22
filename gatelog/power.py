"""Two requests to Windows, needed when the phone is the camera and nobody touches the laptop.

Windows slows down programs that are not in front: one live picture then takes about 1.3 seconds instead of
0.4 (measured on 22 December 2026). And an unused laptop goes to sleep, which would end the connection.
"""
import ctypes
import sys

POWER_THROTTLING, SLOWER_IN_BACKGROUND = 4, 1  # names in the Windows documentation: ProcessPowerThrottling, EXECUTION_SPEED
UNTIL_CHANGED, SYSTEM_NEEDED = 0x80000000, 1   # ES_CONTINUOUS, ES_SYSTEM_REQUIRED


class Throttling(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]


def kernel():
    return ctypes.WinDLL("kernel32") if sys.platform == "win32" else None


def full_speed():
    """Do not slow this program down while another window is in front. Returns True when Windows agreed."""
    windows = kernel()
    if windows is None:
        return False
    windows.GetCurrentProcess.restype = ctypes.c_void_p
    windows.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    wish = Throttling(1, SLOWER_IN_BACKGROUND, 0)
    return bool(windows.SetProcessInformation(windows.GetCurrentProcess(), POWER_THROTTLING, ctypes.byref(wish), ctypes.sizeof(wish)))


def keep_awake(on):
    """on=True: the laptop does not go to sleep by itself. The screen may still turn off."""
    windows = kernel()
    if windows is None:
        return False
    windows.SetThreadExecutionState.argtypes = [ctypes.c_ulong]
    return bool(windows.SetThreadExecutionState(UNTIL_CHANGED | (SYSTEM_NEEDED if on else 0)))
