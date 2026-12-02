from pathlib import Path
from tempfile import TemporaryDirectory


def publish(directory, files):
    """Stage the complete output before replacing any destination file."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in files:
        target = directory / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"输出位置不是普通文件：{target}")
    with TemporaryDirectory(prefix=".weibo-", dir=directory) as staging:
        staged = Path(staging)
        for name, (contents, encoding) in files.items():
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if encoding is None:
                target.write_bytes(contents)
            else:
                with target.open("w", encoding=encoding, newline="") as stream:
                    stream.write(contents)
        for name in files:
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / name).replace(target)
