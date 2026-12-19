"""Private Linux filesystem per task. Only the trusted launcher runs as root."""
import errno
import os
from pathlib import Path
import re
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile


def launch(root, uid, cwd, *command):
    # Separate interpreter: no preexec_fn or inherited Python state from worker threads.
    import pyseccomp as seccomp

    policy = seccomp.SyscallFilter(defaction=seccomp.ALLOW)
    for name in ("socket", "socketpair", "setsid", "setpgid", "ptrace", "unshare",
                 "setns", "mount", "chroot", "io_uring_setup", "process_vm_readv",
                 "process_vm_writev", "bpf", "keyctl", "add_key", "request_key"):
        policy.add_rule(seccomp.ERRNO(errno.EPERM), name)
    policy.set_attr(seccomp.Attr.CTL_NNP, 1)
    os.chroot(root)
    os.chdir("/")
    os.setgroups([])
    os.setgid(int(uid))
    os.setuid(int(uid))
    if os.getuid() == 0 or os.geteuid() == 0:
        raise RuntimeError("Refusing privileged task")
    for kind, limit in [(resource.RLIMIT_CORE, 0), (resource.RLIMIT_NPROC, 64),
                        (resource.RLIMIT_FSIZE, 512 << 20), (resource.RLIMIT_CPU, 200),
                        (resource.RLIMIT_AS, 4 << 30)]:
        resource.setrlimit(kind, (limit, limit))
    policy.load()
    os.chdir(cwd)
    os.execve(command[0], command, {
        "PATH": "/bin", "HOME": "/workspace", "LANG": "C.UTF-8",
        "JOBLIB_MULTIPROCESSING": "0",
        "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": "/tmp/mpl", "PYTHONUTF8": "1",
    })


def build_runtime(root):
    """Stage trusted binaries once. Never mount the repository or host /proc."""
    if os.geteuid() != 0:
        raise RuntimeError("Local isolation requires chroot, setuid and setgid privileges")
    for name in ("bin", "lib", "dev", "tmp", "workspace"):
        (root / name).mkdir()
    commands = ("bash cat ls grep head tail sed awk cut sort uniq wc find xargs "
                "pwd id whoami date echo printf touch mkdir cp mv rm rmdir ln readlink "
                "realpath stat du tr tee sleep env true false basename dirname diff "
                "paste split seq chmod timeout gzip zcat sqlite3").split()
    binaries = [Path(sys.executable).resolve()]
    shutil.copyfile(binaries[0], root / "bin/python")
    (root / "bin/python3").symlink_to("python")
    (root / "bin/sh").symlink_to("bash")
    for name in commands:
        path = shutil.which(name)
        if path:
            binaries.append(Path(path).resolve())
            shutil.copyfile(path, root / "bin" / name)
    for path in (root / "bin").iterdir():
        path.chmod(0o755)

    stdlib = Path(sysconfig.get_path("stdlib"))
    for prefix in ("install", "usr"):
        (root / prefix).symlink_to(".")
    target = root / "lib" / stdlib.name
    skip = shutil.ignore_patterns("site-packages", "__pycache__", "tests", "test", "*.pyc")
    shutil.copytree(stdlib, target, ignore=skip)
    packages = Path(sysconfig.get_path("purelib"))
    site = target / "site-packages"
    site.mkdir()
    # Stage only the approved analysis packages and their installed dependencies.
    from importlib.metadata import distribution
    from packaging.requirements import Requirement

    pending = ["duckdb", "PyYAML", "pandas", "numpy", "scipy", "scikit-learn",
               "statsmodels", "tabulate", "openpyxl", "matplotlib", "seaborn",
               "plotly", "pyarrow", "xgboost-cpu", "tzdata"]
    seen = set()
    entries = set()
    while pending:
        dist = distribution(pending.pop())
        if dist.name in seen:
            continue
        seen.add(dist.name)
        for dep in map(Requirement, dist.requires or []):
            if dep.marker is None or dep.marker.evaluate({"extra": ""}):
                pending.append(dep.name)
        for file in dist.files or []:
            if not file.is_absolute() and file.parts[0] not in ("..", "__pycache__"):
                entries.add(file.parts[0])
    for name in sorted(entries):
        path = packages / name
        if path.is_dir():
            shutil.copytree(path, site / name, ignore=skip)
        else:
            shutil.copyfile(path, site / name)
    shutil.copyfile(Path(__file__).parent / "spider_agent/envs/utils.py", site / "file_utils.py")
    # Resolve dynamic dependencies of trusted executables and extension modules.
    libs = subprocess.run(
        ["ldd", *binaries, *target.rglob("*.so")], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    for source in set(re.findall(r"^\s*(?:\S+ => )?(/\S+) \(0x", libs, re.M)):
        path = Path(source)
        if path.is_relative_to(root):
            continue
        dest = root / ("lib64" if path.parent.name == "lib64" else "lib") / path.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, dest)
        dest.chmod(0o755)
    for path in target.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


class TaskRuntime:
    def __init__(self, template, root):
        self.root = root
        self.uid = secrets.randbelow(1_000_000_000) + 1_000_000_000
        subprocess.run(["cp", "-al", template, root], check=True)
        root.chmod(0o755)
        self.workspace = root / "workspace"
        (root / "dev/null").touch()
        (root / "dev/null").chmod(0o666)
        for directory in (self.workspace, root / "tmp"):
            os.chown(directory, self.uid, self.uid)
            directory.chmod(0o700)

    def execute(self, cwd, command, data="", timeout=200):
        with tempfile.TemporaryFile() as stream:
            proc = subprocess.Popen(
                [sys.executable, "-I", __file__, self.root, str(self.uid), cwd, *command],
                stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, env={"PATH": "/usr/bin:/bin"}, cwd="/")
            try:
                proc.communicate(data.encode(), timeout=timeout)
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            stream.seek(0)
            text = stream.read(160004).decode(errors="ignore").strip()
            return proc.returncode, text

    def check(self):
        code, text = self.execute("/workspace", ["/bin/bash", "-c",
            'test "$(id -u)" != 0 && python -I -c "import pandas,sqlite3,duckdb,file_utils; '
            'import sklearn.linear_model,scipy,statsmodels.api,tabulate,openpyxl; '
            'import matplotlib.pyplot,seaborn,plotly,pyarrow,xgboost; print(123)"'])
        if code or text != "123":
            raise RuntimeError(f"Task isolation check failed: {text}")


if __name__ == "__main__":
    launch(*sys.argv[1:])
