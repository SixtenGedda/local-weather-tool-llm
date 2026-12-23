import os, subprocess, sys
repo='/content/llama.cpp'
if not os.path.isdir(repo):
    subprocess.run(['git','clone','--depth','1','https://github.com/ggml-org/llama.cpp.git',repo], check=True)
subprocess.run([sys.executable, f'{repo}/convert_hf_to_gguf.py',
    '/content/runbook-search-v4-merged', '--outfile',
    '/content/runbook-search-v4-f16.gguf', '--outtype', 'f16'], check=True)
print('GGUF conversion complete', flush=True)
