
with open("antigravity_reconstructed.png", "rb") as f:
    header = f.read(8)
    print(f"Header: {header}")
    if header == b'\x89PNG\r\n\x1a\n':
        print("Valid PNG signature")
    else:
        print("Invalid PNG signature")
