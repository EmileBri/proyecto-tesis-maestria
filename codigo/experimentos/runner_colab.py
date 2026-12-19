import os
import sys
import subprocess
import tarfile

print("=== INICIANDO RUNNER COLAB PARA WORD2VEC ===")

# 1. Extraer tarball
if os.path.exists('/content/datos_w2v_bundle.tar.gz'):
    with tarfile.open('/content/datos_w2v_bundle.tar.gz') as tar:
        tar.extractall('/content')
    print("✓ Tarball de datos extraído exitosamente.")

# 2. Instalar dependencias si faltan
try:
    import gensim
    print(f"✓ gensim disponible: {gensim.__version__}")
except ImportError:
    print("Instalando gensim...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gensim"])

# 3. Ejecutar script principal
print("Ejecutando /content/ejecutar_word2vec_colab.py...")
ret = subprocess.run([sys.executable, "/content/ejecutar_word2vec_colab.py"])
if ret.returncode != 0:
    print(f"ERROR: el script falló con código {ret.returncode}")
    sys.exit(ret.returncode)

print("=== EJECUCIÓN COLAB CONCLUIDA EXITOSAMENTE ===")
