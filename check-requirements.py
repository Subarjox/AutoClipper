from importlib.metadata import version, PackageNotFoundError
from packaging.requirements import Requirement

missing = []

with open("requirements.txt", encoding="utf-8") as f:
    requirements = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#")
    ]

for req_str in requirements:
    try:
        req = Requirement(req_str)
        installed_version = version(req.name)

        if req.specifier and installed_version not in req.specifier:
            print(
                f"⚠ {req.name}: installed {installed_version}, expected {req.specifier}"
            )

    except PackageNotFoundError:
        missing.append(req.name)

if missing:
    print("\n❌ Missing packages:")
    for pkg in missing:
        print(f" - {pkg}")
else:
    print("\n✅ Semua package sudah terinstall")