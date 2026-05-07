#!/bin/bash
set -euo pipefail

# ================= 配置 =================
INSTALL_DIR="$HOME/hindsight_system"
MODEL_DIR="$INSTALL_DIR/models"
APP_DIR="$INSTALL_DIR/app"
VENV_DIR="$INSTALL_DIR/venv"
LLAMACPP_DIR="$INSTALL_DIR/llama.cpp"

LLM_MODEL_NAME="Meta-Llama-3-8B-Instruct-Q8_0.gguf"
LLM_MODEL_PATH="$MODEL_DIR/$LLM_MODEL_NAME"
LLM_MODEL_URL="https://hf-mirror.com/bartowski/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/$LLM_MODEL_NAME"

EMBEDDING_DIR="$MODEL_DIR/all-MiniLM-L6-v2"
EMBEDDING_BASE_URL="https://hf-mirror.com/sentence-transformers/all-MiniLM-L6-v2/resolve/main"

LLM_PORT=8080
MEM_PORT=8000

GH_MIRRORS=(
  "https://ghfast.top/"
  "https://gh.xxooo.cf/"
  ""
)

USER_NAME="$(id -un)"

log(){ echo -e "\033[1;32m[INFO]\033[0m $1"; }
err(){ echo -e "\033[1;31m[ERROR]\033[0m $1"; exit 1; }

require_sudo(){
  sudo -v || err "需要 sudo 权限"
}

# ================= 清理旧服务（保留模型） =================
clean_services(){
  log "清理旧 systemd 服务..."
  for svc in llama-cpp-server hindsight-server; do
    sudo systemctl stop $svc 2>/dev/null || true
    sudo systemctl disable $svc 2>/dev/null || true
    sudo rm -f /etc/systemd/system/$svc.service
  done
  sudo systemctl daemon-reload

  log "清理旧 app/venv（保留模型）..."
  rm -rf "$APP_DIR" "$VENV_DIR"
  mkdir -p "$MODEL_DIR" "$APP_DIR"
}

# ================= 克隆 llama.cpp =================
clone_llama(){
  [ -d "$LLAMACPP_DIR" ] && return
  for m in "${GH_MIRRORS[@]}"; do
    url="${m}https://github.com/ggerganov/llama.cpp"
    log "尝试克隆: $url"
    git clone --depth 1 "$url" "$LLAMACPP_DIR" && return || true
  done
  err "llama.cpp 克隆失败"
}

# ================= 寻找 llama-server =================
find_llama_bin(){
  find "$LLAMACPP_DIR" -type f -name "llama-server" | head -1
}

# ================= 健康检查 =================
wait_port(){
  local port=$1 endpoint=$2
  for i in {1..60}; do
    if curl -sf "http://localhost:$port$endpoint" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

# ================= 下载嵌入模型 =================
download_embedding_model(){
  if [ -d "$EMBEDDING_DIR" ] && [ -f "$EMBEDDING_DIR/model.safetensors" ]; then
    log "嵌入模型已存在，跳过下载"
    return
  fi

  log "下载嵌入模型 (all-MiniLM-L6-v2)..."
  mkdir -p "$EMBEDDING_DIR"

  local files=(
    "config.json"
    "model.safetensors"
    "tokenizer.json"
    "tokenizer_config.json"
    "special_tokens_map.json"
    "1_Pooling/config.json"
    "modules.json"
    "sentence_bert_config.json"
  )

  for f in "${files[@]}"; do
    local url="$EMBEDDING_BASE_URL/$f"
    local out="$EMBEDDING_DIR/$f"
    mkdir -p "$(dirname "$out")"
    log "  下载: $f"
    wget -q --show-progress -O "$out" "$url" || {
      err "下载失败: $url"
    }
  done

  log "嵌入模型下载完成"
}

# ================= 主流程 =================
require_sudo
clean_services

log "安装系统依赖..."
sudo apt-get update
sudo apt-get install -y build-essential cmake git wget curl \
  python3-venv python3-pip libgomp1

# -------- Python 虚拟环境 --------
log "创建虚拟环境..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install \
  "faiss-cpu>=1.8.0" \
  "sentence-transformers>=2.6.0" \
  "numpy<2.0" fastapi uvicorn requests \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

# -------- 下载嵌入模型 --------
download_embedding_model

# -------- 编译 llama.cpp --------
log "编译 llama.cpp..."
clone_llama
cd "$LLAMACPP_DIR"
cmake -B build -DLLAMA_NATIVE=ON -DLLAMA_OPENMP=ON
cmake --build build -j $(nproc)
cd -

LLAMA_BIN=$(find_llama_bin)
[ -z "$LLAMA_BIN" ] && err "未找到 llama-server"
log "llama-server 路径: $LLAMA_BIN"

# -------- 下载大模型 --------
if [ ! -f "$LLM_MODEL_PATH" ]; then
  log "下载大模型 (可能需要较长时间)..."
  wget -q --show-progress -O "$LLM_MODEL_PATH" "$LLM_MODEL_URL" || err "大模型下载失败"
else
  log "大模型已存在，跳过"
fi

# ================= 编写终极版 memory 服务代码 =================
cat > "$APP_DIR/hindsight_server.py" <<'PYEOF'
import os, json, numpy as np, faiss, threading
from fastapi import FastAPI, Request
from sentence_transformers import SentenceTransformer

os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

DATA = "data"
os.makedirs(DATA, exist_ok=True)
INDEX = f"{DATA}/faiss.index"
STORE = f"{DATA}/mem.json"

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "all-MiniLM-L6-v2")
model = SentenceTransformer(MODEL_PATH)
dim = model.get_sentence_embedding_dimension()

index = faiss.read_index(INDEX) if os.path.exists(INDEX) else faiss.IndexFlatL2(dim)
mem = json.load(open(STORE)) if os.path.exists(STORE) else []
lock = threading.Lock()

def save():
    faiss.write_index(index, INDEX)
    json.dump(mem, open(STORE, "w"), ensure_ascii=False)

def embed(x):
    return model.encode([x])[0].astype("float32")

app = FastAPI()

# ---------- 标准端点 ----------
@app.get("/health")
def health():
    return {"ok": True}

@app.post("/retain")
async def retain(req: Request):
    body = await req.json()
    text = (body.get("text") or "").strip()
    if not text:
        return {"skip": "empty"}
    vec = embed(text)
    with lock:
        index.add(vec.reshape(1, -1))
        mem.append({"text": text})
        save()
    return {"ok": True}

@app.post("/recall")
async def recall(req: Request):
    body = await req.json()
    q = body.get("query") or body.get("text")
    if not q or index.ntotal == 0:
        return []
    vec = embed(q)
    D, I = index.search(vec.reshape(1, -1), 5)
    return [{"text": mem[i]["text"]} for i in I[0] if i < len(mem)]

# ---------- 万能通配符：捕获所有其他 POST 请求 ----------
# 必须放在最后，否则会覆盖具体路由。
# 任何未定义的 POST 路径（如 /search, /v1/default/banks/hermes/memories）
# 都会被转发到 recall 函数处理。
@app.post("/{catchall:path}")
async def catch_all_post(catchall: str, req: Request):
    # 如果路径恰好是 retain 但未被匹配（理论上不会），也安全转发给 recall
    return await recall(req)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
PYEOF

# ================= 写入 systemd 服务文件 =================
log "写入 systemd 服务..."

sudo tee /etc/systemd/system/llama-cpp-server.service > /dev/null <<EOF
[Unit]
Description=Llama.cpp Server
After=network.target

[Service]
User=$USER_NAME
WorkingDirectory=$(dirname $LLAMA_BIN)
ExecStart=$LLAMA_BIN -m $LLM_MODEL_PATH --host 0.0.0.0 --port $LLM_PORT --threads $(nproc)
Restart=always
RestartSec=3
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/hindsight-server.service > /dev/null <<EOF
[Unit]
Description=Hindsight Memory
After=network.target

[Service]
User=$USER_NAME
WorkingDirectory=$APP_DIR
Environment="PATH=$VENV_DIR/bin:/usr/bin"
Environment="HF_DATASETS_OFFLINE=1"
Environment="TRANSFORMERS_OFFLINE=1"
Environment="HF_HUB_OFFLINE=1"
ExecStart=$VENV_DIR/bin/python hindsight_server.py
Restart=always
RestartSec=3
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable llama-cpp-server hindsight-server
sudo systemctl restart llama-cpp-server hindsight-server

# ================= 最终健康检查 =================
log "等待服务启动..."

if ! wait_port $LLM_PORT "/health" ; then
  err "LLM 服务未启动，查看: journalctl -u llama-cpp-server -f"
fi

if ! wait_port $MEM_PORT "/health" ; then
  err "Memory 服务未启动，查看: journalctl -u hindsight-server -f"
fi

echo ""
echo "======================================"
echo "🎉 部署成功！记忆服务已开启万能兼容模式。"
echo "LLM 服务: http://<IP>:$LLM_PORT"
echo "Memory 服务: http://<IP>:$MEM_PORT"
echo ""
echo "以下任何 POST 请求都会被正确召回："
echo "  /recall"
echo "  /search"
echo "  /v1/default/banks/hermes/memories"
echo "  /any/custom/path"
echo "======================================"