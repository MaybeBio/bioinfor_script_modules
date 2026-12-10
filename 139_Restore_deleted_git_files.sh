# 本地删除或者
# 远程删除并git pull --rebase origin main 覆盖本地之后
# 在commit历史中找到该文件git在被删除前最近的一次commit，恢复该文件到该commit历史即可
# 比如说日志
git log --all --oneline --full-history -- logs
# b2d01b6c Delete logs directory
# 0c3aa8b9 delete log
git restore --source=0c3aa8b9 --staged --worktree -- logs/
# 然后取消这些文件的 git 追踪，如果有需求
git rm -r --cached -- logs/
