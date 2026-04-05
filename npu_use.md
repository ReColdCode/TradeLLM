## NPU连接指南

### 注意事项

所有操作必须使用校园网

### 连接跳板机

1. 连接命令：ssh sjc@172.26.24.211
2. 输入密码：Abcd1234

### 连接算力机器

1. 测试是否可达：ping 172.26.26.228
2. 连接命令：sudo ssh -i ~/.ssh/id_rsa jovyan@172.26.26.228 -p 2222
3. 输入密码：Abcd1234
4. 检查显卡：

- 首先执行四条命令：

```` bash 
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/driver/lib64/common
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/driver/lib64/driver
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/Ascend/driver/tools/hccn_tool/
````

- 然后输入命令：

```` bash
watch -n 0.1 npu-smi info(监测NPU)
top(监测CPU)
````

### 上传文件方法

1. 上传到跳板机：rsync -avzP file.name sjc@172.26.24.211:/home/sjc (在本地使用)
2. 上传到算力机：rsync -avzP -e "ssh -i ~/.ssh/id_rsa -p 2222" file.name jovyan@172.26.26.228:/home/jovyan (在跳板机使用)
3. 回传到跳板机：rsync -avzP file.name sjc@172.26.24.211:/home/sjc (在算力机使用)
4. 回传到本机：rsync -avzP sjc@172.26.24.211:/home/sjc/file.name /Users/chao/desktop (在本地使用)

## 跳板机挂载算力机

```` bash
ssh sjc@172.26.24.211

sudo apt update
sudo apt install sshfs

# 在跳板机上创建挂载目录
mkdir -p ~/dir_name

# 配置SSH密钥认证
ssh-keygen -t rsa -b 4096
ssh-copy-id -i ~/.ssh/id_rsa.pub -p 2222 jovyan@172.26.26.228

# 挂载远程文件夹
sshfs -o port=2222 -o IdentityFile=~/.ssh/id_rsa jovyan@172.26.26.228:/home/jovyan ~/jovyan

# 卸载远程文件夹
fusermount -u /home/sjc/jovyan
````

## MPI环境配置

```` bash
wget http://www.mpich.org/static/downloads/3.2.1/mpich-3.2.1.tar.gz

tar -zxvf mpich-3.2.1.tar.gz

cd mpich-3.2.1 && ./configure --disable-fortran --prefix=/usr/local/mpich-3.2.1 && make && make install

export INSTALL_DIR=/usr/local/Ascend/ascend-toolkit/latest
export PATH=/usr/local/mpich-3.2.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/mpich-3.2.1/lib:${INSTALL_DIR}/lib64:$LD_LIBRARY_PATH

cd ${INSTALL_DIR}/tools/hccl_test && make MPI_HOME=/usr/local/mpich-3.2.1 ASCEND_DIR=${INSTALL_DIR}

mpirun -n 4 ./bin/all_reduce_test -p 4 -b 8K -e 64M -f 2 -d fp32 -o sum
````
