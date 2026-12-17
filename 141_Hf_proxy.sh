# 1. 在 Windows 的 PowerShell 里查自己的 Tailscale IP：
tailscale ip -4
 
# 2. 设置hf 代理：
# 此处使用windows本地ip x.y.z（vpn代理端口7897）
# 若在ssh cofig中使用forwarding，则此处使用localhost ip
export http_proxy=http://100.x.y.z:7897
export https_proxy=http://100.x.y.z:7897
 
# 3. 验证（先测端口通不通，再测代理）：
curl -I https://huggingface.co

# 4. 其余下数据集等类似
