"""Read-only F7/F8 polling independent of capture, localization and disk I/O.

No hooks, hotkey registration, key suppression, focus changes or input injection.
Only these two keys and modifier state are read; no general key recording.
"""
import ctypes
from ctypes import wintypes
import os
import queue
import threading
import time


class InputPermissionProbe:
    """Query process tokens only. Never elevate, attach input or change focus."""
    def __init__(self):
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.advapi=ctypes.WinDLL('advapi32',use_last_error=True)
        self.user=ctypes.WinDLL('user32',use_last_error=True)
        self.kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        self.kernel.OpenProcess.restype=wintypes.HANDLE
        self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        self.kernel.CloseHandle.restype=wintypes.BOOL
        self.kernel.ProcessIdToSessionId.argtypes=[wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
        self.kernel.ProcessIdToSessionId.restype=wintypes.BOOL
        self.advapi.OpenProcessToken.argtypes=[wintypes.HANDLE,wintypes.DWORD,ctypes.POINTER(wintypes.HANDLE)]
        self.advapi.OpenProcessToken.restype=wintypes.BOOL
        self.advapi.GetTokenInformation.argtypes=[wintypes.HANDLE,ctypes.c_int,wintypes.LPVOID,
                                                 wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
        self.advapi.GetTokenInformation.restype=wintypes.BOOL
        self.user.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
        self.user.GetWindowThreadProcessId.restype=wintypes.DWORD

    def process(self,pid):
        session=wintypes.DWORD()
        session_id=session.value if self.kernel.ProcessIdToSessionId(pid,ctypes.byref(session)) else None
        # Read-only QUERY_LIMITED_INFORMATION and TOKEN_QUERY access.
        process=self.kernel.OpenProcess(0x1000,False,pid)
        token=wintypes.HANDLE()
        try:
            if not process or not self.advapi.OpenProcessToken(process,8,ctypes.byref(token)):
                return dict(pid=pid,session_id=session_id,elevated=None,error=ctypes.get_last_error())
            elevation=wintypes.DWORD();size=wintypes.DWORD()
            if not self.advapi.GetTokenInformation(token,20,ctypes.byref(elevation),ctypes.sizeof(elevation),ctypes.byref(size)):
                return dict(pid=pid,session_id=session_id,elevated=None,error=ctypes.get_last_error())
            return dict(pid=pid,session_id=session_id,elevated=bool(elevation.value),error=None)
        finally:
            if token.value:self.kernel.CloseHandle(token)
            if process:self.kernel.CloseHandle(process)

    def __call__(self,hwnd):
        own=self.process(os.getpid());pid=wintypes.DWORD()
        self.user.GetWindowThreadProcessId(hwnd,ctypes.byref(pid))
        target=self.process(pid.value) if pid.value else None
        warning='';status='unknown'
        if target and own['session_id'] is not None and target['session_id'] is not None and own['session_id']!=target['session_id']:
            status='session_mismatch';warning='所选游戏与实验端不在同一 Windows 会话，无法读取游戏中的 F7/F8。'
        elif target and own['elevated'] is False and target['elevated'] is True:
            status='elevation_mismatch';warning='游戏为管理员权限，实验端为普通权限：F7/F8 可能被 Windows 隔离。请确认后以同等权限启动实验端，或使用网页按钮。'
        elif (target and own['elevated'] is not None and target['elevated'] is not None and
              own['session_id'] is not None and own['session_id']==target['session_id']):
            status='compatible'
        return dict(listener=own,target=target,status=status,warning=warning)


class NativeHotkeys:
    interval=.008

    def __init__(self,target_getter,handler,*,user32=None,clock=time.monotonic,permission_getter=None):
        self.target_getter=target_getter
        self.handler=handler
        self.user32=user32
        self.clock=clock
        self.permission_getter=permission_getter
        self.down=None
        self.stop=threading.Event()
        self.events=queue.Queue(maxsize=16)
        self.lock=threading.Lock()
        self.stats=dict(running=False,poll_interval_ms=8.,foreground_hwnd=0,target_hwnd=0,
                        seen={},accepted={},rejected={},last_event=None,error='',input_permissions=None)
        self.poll_thread=None
        self.action_thread=None
        self.permission_thread=None

    def _bind(self):
        if self.user32 is None:
            if self.permission_getter is None:self.permission_getter=InputPermissionProbe()
            # Private function signatures cannot be overwritten by another
            # module using the process-global ctypes.windll.user32 object.
            self.user32=ctypes.WinDLL('user32',use_last_error=True)
            self.user32.GetAsyncKeyState.argtypes=[ctypes.c_int]
            self.user32.GetAsyncKeyState.restype=wintypes.SHORT
            self.user32.GetForegroundWindow.argtypes=[]
            self.user32.GetForegroundWindow.restype=wintypes.HWND
            self.user32.GetAncestor.argtypes=[wintypes.HWND,wintypes.UINT]
            self.user32.GetAncestor.restype=wintypes.HWND
        if self.down is None:
            self.down={key:bool(self.user32.GetAsyncKeyState(v)&0x8000) for key,v in (('F7',0x76),('F8',0x77))}

    def snapshot(self):
        with self.lock:
            return dict(self.stats,seen=dict(self.stats['seen']),accepted=dict(self.stats['accepted']),
                        rejected=dict(self.stats['rejected']),
                        last_event=dict(self.stats['last_event']) if self.stats['last_event'] else None,
                        input_permissions=copy_permissions(self.stats['input_permissions']))

    def check_permissions_once(self):
        if self.permission_getter is None:return
        hwnd,generation=self.target_getter()
        try:
            permissions=self.permission_getter(int(hwnd or 0))
        except Exception as exc:
            permissions=dict(status='unknown',warning='',error=str(exc))
        # A slow token query must not publish diagnostics for a new selection.
        if (hwnd,generation)!=self.target_getter():return
        with self.lock:self.stats['input_permissions']=permissions

    def poll_once(self):
        self._bind()
        hwnd,generation=self.target_getter()
        hwnd=int(hwnd or 0);foreground=int(self.user32.GetForegroundWindow() or 0)
        with self.lock:
            self.stats.update(foreground_hwnd=foreground,target_hwnd=hwnd,last_poll_at=self.clock())
        for key,vk in (('F7',0x76),('F8',0x77)):
            down=bool(self.user32.GetAsyncKeyState(vk)&0x8000)
            edge=down and not self.down[key];self.down[key]=down
            if not edge:continue
            modified=any(self.user32.GetAsyncKeyState(v)&0x8000 for v in (0x10,0x11,0x12,0x5B,0x5C))
            focused=bool(hwnd and foreground and (foreground==hwnd or
                (int(self.user32.GetAncestor(foreground,2) or 0)==int(self.user32.GetAncestor(hwnd,2) or 0)!=0)))
            reason='modified' if modified else 'not_selected_game' if not focused else 'queued'
            event=dict(key=key,hwnd=hwnd,generation=generation,at=self.clock(),reason=reason)
            if reason=='queued':
                try:self.events.put_nowait(event)
                except queue.Full:event['reason']='queue_full'
            with self.lock:
                self.stats['seen'][key]=self.stats['seen'].get(key,0)+1
                if event['reason']!='queued':
                    r=event['reason'];self.stats['rejected'][r]=self.stats['rejected'].get(r,0)+1
                self.stats['last_event']=event

    def dispatch_once(self,timeout=0.):
        try:event=self.events.get(timeout=timeout)
        except queue.Empty:return False
        try:
            if self.stop.is_set():return False
            if self.clock()-event['at']>1.:
                raise ValueError('stale_press')
            self.handler(event)
            with self.lock:
                key=event['key'];self.stats['accepted'][key]=self.stats['accepted'].get(key,0)+1
                self.stats['error']=''
                self.stats['last_event']=dict(event,reason='handled')
            return True
        except Exception as exc:
            with self.lock:
                self.stats['error']=str(exc)
                self.stats['last_event']=dict(event,reason='action_rejected',error=str(exc))
                self.stats['rejected']['action_rejected']=self.stats['rejected'].get('action_rejected',0)+1
            return False
        finally:self.events.task_done()

    def start(self):
        if self.poll_thread is not None:return
        self._bind() # A key held before startup must not toggle anything.
        def poll():
            with self.lock:self.stats['running']=True
            try:
                while not self.stop.is_set():
                    self.poll_once();self.stop.wait(self.interval)
            except Exception as exc:
                with self.lock:self.stats['error']=str(exc)
            finally:
                with self.lock:self.stats['running']=False
        def actions():
            while not self.stop.is_set():self.dispatch_once(.1)
        def permissions():
            while not self.stop.is_set():
                self.check_permissions_once();self.stop.wait(1.)
        self.poll_thread=threading.Thread(target=poll,name='LabHotkeyPoll',daemon=True)
        self.action_thread=threading.Thread(target=actions,name='LabHotkeyActions',daemon=True)
        self.poll_thread.start();self.action_thread.start()
        if self.permission_getter is not None:
            self.permission_thread=threading.Thread(target=permissions,name='LabHotkeyPermissions',daemon=True)
            self.permission_thread.start()

    def close(self):
        self.stop.set()
        for thread in (self.poll_thread,self.action_thread,self.permission_thread):
            if thread and thread is not threading.current_thread():thread.join(timeout=2.)


def copy_permissions(value):
    if value is None:return None
    return {key:dict(item) if isinstance(item,dict) else item for key,item in value.items()}
