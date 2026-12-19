import os, sys

print("=== INSPECCIÓN REMOTA ===")
print("Archivos en /content:")
for f in os.listdir('/content'):
    print(" ", f)

if os.path.exists('/content/resultados'):
    for root, dirs, files in os.walk('/content/resultados'):
        print(f"Dir: {root}")
        for file in files:
            print(f"  {file}")

print("Procesos python:")
os.system("ps -ef | grep python")
