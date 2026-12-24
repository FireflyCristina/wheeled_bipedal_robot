"""Redirect only the audited IDF 4.4.7 I2C master event wait, never global RTOS calls."""
Import("env")
import hashlib
import subprocess
from pathlib import Path

sdk = Path(env.PioPlatform().get_package_dir("framework-arduinoespressif32"))
archive = sdk / "tools/sdk/esp32s3/lib/libdriver.a"
dest = env.File("$BUILD_DIR/i2c_bounded.o")

def bounded_driver(target, source, env):
    out = Path(target[0].abspath)
    obj = out.parent / "i2c.c.obj"
    tools = Path(env.PioPlatform().get_package_dir("toolchain-xtensa-esp32s3")) / "bin"
    ar = str(tools / "xtensa-esp32s3-elf-ar")
    copy = str(tools / "xtensa-esp32s3-elf-objcopy")
    # Extract as a file: Windows ar can translate newlines on stdout.
    subprocess.check_call([ar, "x", source[0].abspath, obj.name], cwd=str(out.parent))
    data = obj.read_bytes()
    # This exact object has one xQueueReceive call, in i2c_master_cmd_begin.
    if hashlib.sha256(data).hexdigest() != "a1bf30f9fcd5716abf7b554656bf55be1f50351a85991a0ec38f2ad4708ee8e1":
        raise RuntimeError("Unverified I2C driver. Review event wait before changing SDK.")
    subprocess.check_call([copy, "--redefine-sym", "xQueueReceive=robotI2cReceive", str(obj), str(out)])

if "PIOMAINPROG" in env:  # Upload-only (nobuild) has no linker target.
    driver = env.Command(dest, [str(archive), env.File("$PROJECT_DIR/tools/i2c_wait.py")], bounded_driver)
    env.Depends(env["PIOMAINPROG"], driver)
    env.Prepend(LINKFLAGS=[dest.get_abspath()])
