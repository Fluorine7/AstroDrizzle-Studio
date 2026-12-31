"""Deploy the Qt Widgets bundle, close its Mach-O dependency graph and ad-hoc sign it."""
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


SYSTEM = ("/System/Library/", "/usr/lib/", "/Library/Apple/System/Library/")
DEPENDENCY = {"LC_LOAD_DYLIB", "LC_REEXPORT_DYLIB", "LC_LOAD_WEAK_DYLIB",
              "LC_LAZY_LOAD_DYLIB", "LC_LOAD_UPWARD_DYLIB"}
MACHO = {bytes.fromhex(m) for m in ("cffaedfe", "feedfacf", "cafebabe", "cafebabf")}


def commands(binary):
    """Read dependencies, install names and deployment targets for all bundled slices."""
    output = subprocess.check_output(["/usr/bin/otool", "-l", binary], text=True)
    kind = None
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("cmd "):
            kind = line[4:]
        elif ((kind == "LC_BUILD_VERSION" and line.startswith("minos ")) or
              (kind == "LC_VERSION_MIN_MACOSX" and line.startswith("version "))):
            yield kind, line.split()[1]
            kind = None
        elif kind and line.startswith(("name ", "path ")):
            path, offset, _ = line.split(" ", 1)[1].rpartition(" (offset ")
            if offset:
                yield kind, path
            kind = None


def macho_files(contents):
    for file in contents.rglob("*"):
        if file.is_file() and not file.is_symlink():
            with file.open("rb") as stream:
                if stream.read(4) in MACHO:
                    yield file


def relative_library(name):
    # Frameworks keep their versioned install names, regular dylibs keep their ABI suffix.
    parts = Path(name).parts
    for i, part in enumerate(parts):
        if part.endswith(".framework"):
            return Path(*parts[i:])
    return Path(name).name


def version_tuple(value):
    major, minor, patch, *_ = [*map(int, value.split(".")), 0, 0]
    return major, minor, patch


def close_dependencies(app, deployment_target):
    contents = app / "Contents"
    frameworks = contents / "Frameworks"
    executables = contents / "MacOS"
    plist = contents / "Info.plist"
    with plist.open("rb") as stream:
        info = plistlib.load(stream)
    main = executables / info["CFBundleExecutable"]
    minimum = deployment_target
    architectures = set(subprocess.check_output(["/usr/bin/lipo", "-archs", main], text=True).split())
    binaries = list(macho_files(contents))
    for binary in binaries:
        slices = set(subprocess.check_output(["/usr/bin/lipo", "-archs", binary], text=True).split())
        if not architectures <= slices:
            raise ValueError(f"{binary.name}: missing CPU architectures {architectures - slices}")
        if slices != architectures and len(architectures) == 1:
            # Official Qt ships universal frameworks. Keep the architecture of this executable.
            tmp = binary.with_name(binary.name + ".thin")
            subprocess.run(["/usr/bin/lipo", binary, "-thin", next(iter(architectures)), "-output", tmp],
                           check=True)
            tmp.chmod(binary.stat().st_mode)
            tmp.replace(binary)
        changes = []
        load_commands = set(commands(binary))
        versions = [v for k, v in load_commands if k in ("LC_BUILD_VERSION", "LC_VERSION_MIN_MACOSX")]
        if not versions:
            raise ValueError(f"{binary.name}: missing macOS deployment target")
        required = max(versions, key=version_tuple)
        if deployment_target and version_tuple(required) > version_tuple(deployment_target):
            raise ValueError(f"{binary.name} requires macOS {required}, above target {deployment_target}")
        if not minimum or version_tuple(required) > version_tuple(minimum):
            minimum = required
        bundle_rpaths = {("LC_RPATH", "@executable_path/../Frameworks"), ("LC_RPATH", "@loader_path/../Frameworks")}
        if binary.parent == executables and bundle_rpaths.isdisjoint(load_commands):
            changes.extend(["-add_rpath", "@executable_path/../Frameworks"])
        for kind, name in sorted(load_commands):
            if kind == "LC_RPATH" and name.startswith("/") and not name.startswith(SYSTEM):
                changes.extend(["-delete_rpath", name])
            if kind == "LC_ID_DYLIB" and name.startswith("/"):
                changes.extend(["-id", "@rpath/" + binary.relative_to(frameworks).as_posix()])
            if kind not in DEPENDENCY or name.startswith(SYSTEM):
                continue
            if name.startswith("/"):
                local = frameworks / relative_library(name)
                if not local.is_file():
                    # macdeployqt occasionally misses an indirect Homebrew dylib.
                    if local.suffix != ".dylib" or not Path(name).is_file():
                        raise ValueError(f"{binary.name}: missing {name}")
                    shutil.copy2(name, local)
                    binaries.append(local)
                new_name = "@executable_path/../Frameworks/" + local.relative_to(frameworks).as_posix()
                changes.extend(["-change", name, new_name])
            elif name.startswith("@rpath/"):
                local = frameworks / name[len("@rpath/"):]
            elif name.startswith("@loader_path/"):
                local = binary.parent / name[len("@loader_path/"):]
            elif name.startswith("@executable_path/"):
                local = executables / name[len("@executable_path/"):]
            else:
                raise ValueError(f"{binary.name}: unsupported load path {name}")
            if not local.is_file() or not local.resolve().is_relative_to(contents):
                raise ValueError(f"{binary.name}: external or missing dependency {name}")
        if changes:
            binary.chmod(binary.stat().st_mode | 0o200)
            subprocess.run(["/usr/bin/install_name_tool", *changes, binary], check=True)
    # Finder must see the same minimum as the final Mach-O files, including Qt plugins.
    info["LSMinimumSystemVersion"] = minimum
    with plist.open("wb") as stream:
        plistlib.dump(info, stream, sort_keys=False)
    return binaries


def sign(app, binaries):
    # Sign from the leaves upwards. Signing the framework directory seals its resources.
    frameworks = set()
    leaves = []
    for binary in binaries:
        framework = next((p for p in binary.parents if p.suffix == ".framework"), None)
        if framework:
            frameworks.add(framework)
        elif binary.parent != app / "Contents" / "MacOS":
            leaves.append(binary)
    for target in [*leaves, *sorted(frameworks, key=lambda p: -len(p.parts)), app]:
        result = subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", target],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout)
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app], check=True)


def identifier(app):
    with (app / "Contents" / "Info.plist").open("rb") as stream:
        return plistlib.load(stream)["CFBundleIdentifier"]


def main():
    source, destination = map(Path, sys.argv[1:3])
    deployment_target = sys.argv[3]
    tool, *plugins = map(Path, sys.argv[4:])
    if source.resolve() == destination.resolve():
        raise ValueError("install prefix must be separate from the build bundle")
    if destination.is_symlink() or (destination.exists() and identifier(destination) != identifier(source)):
        raise ValueError(f"unrelated destination bundle: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Never patch the build bundle in place or reuse old plug-ins during a reinstall.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        app = Path(tmp).resolve() / source.name
        shutil.copytree(source, app, symlinks=True)
        contents = app / "Contents"
        args = [str(tool), app.name, "-no-plugins", "-no-strip", "-no-codesign"]
        for plugin in plugins:
            group = contents / "PlugIns" / plugin.parent.name
            group.mkdir(parents=True, exist_ok=True)
            copy = group / plugin.name
            shutil.copy2(plugin, copy)
            args.append("-executable=" + str(copy))
        deploy = subprocess.run(args, cwd=app.parent, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        if deploy.returncode or any(line.startswith("ERROR:") for line in deploy.stdout.splitlines()):
            raise RuntimeError(deploy.stdout)
        resources = contents / "Resources"
        resources.mkdir(exist_ok=True)
        (resources / "qt.conf").write_text("[Paths]\nPlugins=PlugIns\n", encoding="utf-8")
        binaries = close_dependencies(app, deployment_target)
        sign(app, binaries)
        # copytree preserves the build directory's timestamp. Icon Services uses the
        # bundle timestamp to notice a changed icon when reinstalling to the same path.
        app.touch()
        backup = app.parent / "previous.app"
        if destination.exists():
            os.rename(destination, backup)
        try:
            os.rename(app, destination)
        except OSError:
            if backup.exists():
                os.rename(backup, destination)
            raise
    print(f"Installed {destination} ({len(binaries)} Mach-O images)", flush=True)


if __name__ == "__main__":
    main()
