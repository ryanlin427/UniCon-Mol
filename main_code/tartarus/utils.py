# from contextlib import contextmanager, redirect_stderr, redirect_stdout
# from os import devnull

# import subprocess
# from subprocess import DEVNULL

# @contextmanager
# def suppress_output(verbose):
#     """Suppress output when """
#     if verbose:
#         pass
#     else:
#         with open(devnull, 'w') as fnull:
#             with redirect_stderr(fnull) as err, redirect_stdout(fnull) as out:
#                 yield (err, out)

# def run_command(command, verbose):
#     if verbose:
#         subprocess.run(command, shell=True)
#     else:
#         subprocess.run(command, shell=True, stdout=DEVNULL, stderr=DEVNULL)
import os
import subprocess
from subprocess import DEVNULL, TimeoutExpired, CalledProcessError
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from os import devnull

@contextmanager
def suppress_output(verbose):
    """Suppress output when verbose is False."""
    if verbose:
        yield
    else:
        with open(devnull, 'w') as fnull:
            with redirect_stderr(fnull), redirect_stdout(fnull):
                yield

def run_command(command: str, verbose: bool = False, timeout: int = 900):
    """
    執行系統 Shell 指令，並加入 Timeout 防卡死機制。

    :param command: 要執行的 shell 指令
    :param verbose: 是否印出詳細 log
    :param timeout: 最大允許執行時間（秒），預設 900 秒 (15 分鐘)
    """
    stdout_target = None if verbose else DEVNULL
    stderr_target = None if verbose else DEVNULL

    try:
        subprocess.run(
            command, 
            shell=True, 
            stdout=stdout_target, 
            stderr=stderr_target, 
            timeout=timeout,
            check=False  # 設為 False，避免 xtb 的 stdout Fortran Warning 中斷 Python 流程
        )
    except TimeoutExpired:
        print(f"\n[Timeout Warning] 指令執行超過 {timeout} 秒被強制中斷: {command}")
        raise