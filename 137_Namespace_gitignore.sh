写法	作用
*.xtc	所有目录，匹配后缀
foo.log	全局所有目录，匹配文件名
/foo.log	仅仓库根目录的 foo.log
traj/foo.log	仅 traj 直接目录下的 foo.log
traj/**/foo.log	traj 及其全部子目录里的 foo.log
*/foo.log	任意一级子目录下 foo.log，根目录不匹配
