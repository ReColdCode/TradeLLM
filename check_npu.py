import os
import shutil
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
import torch_npu
import time


# 设置分布式环境
def setup(rank, world_size):
    """初始化分布式环境"""
    os.environ['MASTER_ADDR'] = 'localhost'  # 设置主节点地址
    os.environ['MASTER_PORT'] = '12355'  # 设置通信端口

    # 初始化进程组，使用HCCL后端
    dist.init_process_group("hccl", rank=rank, world_size=world_size)

    # 设置当前NPU设备
    torch.npu.set_device(rank)
    print(f"Rank {rank} setup on NPU:{rank}")


def cleanup():
    """清理分布式环境"""
    dist.destroy_process_group()


# 定义一个简单的测试模型
class TestModel(nn.Module):
    def __init__(self):
        super(TestModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(1000, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)


# 创建虚拟数据集
class DummyDataset(Dataset):
    def __init__(self, size=1000):
        self.data = torch.randn(size, 1000)
        self.labels = torch.randint(0, 10, (size,))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def test_basic_distributed(rank, world_size):
    """测试基础分布式功能"""
    print(f"Rank {rank}: Starting basic distributed test...")

    try:
        setup(rank, world_size)

        # 测试点对点通信
        tensor = torch.tensor([rank]).npu()

        if rank == 0:
            # Rank 0 发送数据到 Rank 1
            dist.send(tensor=tensor, dst=1)
            print(f"Rank {rank}: Sent tensor to Rank 1")
        elif rank == 1:
            # Rank 1 接收来自 Rank 0 的数据
            dist.recv(tensor=tensor, src=0)
            print(f"Rank {rank}: Received tensor from Rank 0: {tensor.cpu().item()}")

        # 测试集合通信 - AllReduce
        test_tensor = torch.ones(1).npu() * (rank + 1)
        dist.all_reduce(test_tensor, op=dist.ReduceOp.SUM)
        print(f"Rank {rank}: AllReduce result: {test_tensor.cpu().item()}")

        # 确保所有进程同步
        dist.barrier()

        cleanup()
        print(f"Rank {rank}: Basic distributed test PASSED")
        return True

    except Exception as e:
        print(f"Rank {rank}: Basic distributed test FAILED - {e}")
        return False


def test_ddp_training(rank, world_size):
    """测试DDP训练"""
    print(f"Rank {rank}: Starting DDP training test...")

    try:
        setup(rank, world_size)

        # 创建模型并移动到NPU
        model = TestModel().npu()
        ddp_model = DDP(model, device_ids=[rank])

        # 创建数据加载器
        dataset = DummyDataset()
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank
        )
        dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)

        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(ddp_model.parameters(), lr=0.001)

        # 训练一个epoch
        ddp_model.train()
        total_loss = 0

        for batch_idx, (data, target) in enumerate(dataloader):
            data, target = data.npu(), target.npu()

            optimizer.zero_grad()
            output = ddp_model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 10 == 0 and rank == 0:
                print(f'Batch {batch_idx}, Loss: {loss.item():.4f}')

        # 测试模型保存和加载
        if rank == 0:
            torch.save(model.state_dict(), 'test_model.pth')
            print("Model saved successfully")

        dist.barrier()

        # 其他rank加载模型
        if rank != 0:
            model.load_state_dict(torch.load('test_model.pth', map_location=f'npu:{rank}'))
            print(f"Rank {rank}: Model loaded successfully")

        cleanup()
        print(f"Rank {rank}: DDP training test PASSED")
        return True

    except Exception as e:
        print(f"Rank {rank}: DDP training test FAILED - {e}")
        return False


def test_performance(rank, world_size):
    """测试性能"""
    print(f"Rank {rank}: Starting performance test...")

    try:
        setup(rank, world_size)

        # 测试AllReduce性能
        sizes = [1024, 10240, 102400, 1048576]  # 不同大小的张量
        results = {}

        for size in sizes:
            tensor = torch.randn(size).npu()

            # 预热
            for _ in range(5):
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

            # 计时
            start_time = time.time()
            for _ in range(20):
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            torch.npu.synchronize()
            elapsed_time = (time.time() - start_time) / 20

            bandwidth = (size * 4 * 2) / (elapsed_time * 1e6)  # MB/s
            results[size] = bandwidth

            if rank == 0:
                print(f"Size {size}: {bandwidth:.2f} MB/s")

        cleanup()
        print(f"Rank {rank}: Performance test PASSED")
        return results

    except Exception as e:
        print(f"Rank {rank}: Performance test FAILED - {e}")
        return None


def run_hccl_test():
    """运行HCCL性能测试"""
    print("Running comprehensive HCCL performance test...")
    # print("Running HCCL performance test...")
    # try:
    #     from torch_npu.utils import collect_hccl_info
    #
    #     def _fixed_get_mpi_install_path():
    #         """修复后的 get_mpi_install_path 函数"""
    #         mpirun_path = shutil.which('mpirun')
    #         if mpirun_path is None:
    #             return ''
    #         return os.path.dirname(mpirun_path)
    #
    #     collect_hccl_info.get_mpi_install_path = _fixed_get_mpi_install_path
    #
    #     # 单机4卡测试AllReduce性能
    #     import subprocess
    #     result = subprocess.run([
    #         'python', '-m', 'torch_npu.utils.collect_hccl_info',
    #         '--t=all_reduce_test',
    #         '--p=4',
    #         '--b=1048576',
    #         '--e=1048576',
    #         '--n=10',
    #         '--w=2'
    #     ], capture_output=True, text=True)
    #
    #     print("HCCL Test Output:")
    #     print(result.stdout)
    #     if result.stderr:
    #         print("HCCL Test Errors:")
    #         print(result.stderr)
    #
    #     return result.returncode == 0
    #
    # except Exception as e:
    #     print(f"HCCL test failed: {e}")
    #     return False
    import subprocess
    try:
        from torch_npu.utils import collect_hccl_info

        def _fixed_get_mpi_install_path():
            mpirun_path = shutil.which('mpirun')
            if mpirun_path is None:
                return ''
            return os.path.dirname(mpirun_path)

        collect_hccl_info.get_mpi_install_path = _fixed_get_mpi_install_path

        # 测试多个通信操作
        test_types = ['all_reduce_test', 'all_gather_test', 'broadcast_test', 'reduce_scatter_test']

        # 测试不同的数据大小范围
        size_configs = [
            ('1KB-1MB', '1024', '1048576'),  # 小数据量
            ('1MB-16MB', '1048576', '16777216'),  # 中等数据量
            ('16MB-128MB', '16777216', '134217728')  # 大数据量
        ]

        all_results = {}

        for test_type in test_types:
            print(f"\n--- Testing {test_type} ---")
            test_results = {}

            for config_name, start_size, end_size in size_configs:
                print(f"Testing size range: {config_name}")

                result = subprocess.run([
                    'python', '-m', 'torch_npu.utils.collect_hccl_info',
                    f'--t={test_type}',
                    '--p=4',
                    f'--b={start_size}',
                    f'--e={end_size}',
                    '--n=20',  # 增加迭代次数
                    '--w=5'  # 增加预热次数
                ], capture_output=True, text=True, timeout=300)  # 添加超时

                if result.returncode == 0:
                    print(f"{config_name} test PASSED")
                    # 解析输出结果
                    lines = result.stdout.strip().split('\n')
                    test_results[config_name] = lines
                else:
                    print(f"{config_name} test FAILED")
                    print(f"Error: {result.stderr}")

            all_results[test_type] = test_results

        # 打印汇总结果
        print("\n" + "=" * 60)
        print("HCCL Performance Test Summary")
        print("=" * 60)

        for test_type, results in all_results.items():
            print(f"\n{test_type.upper().replace('_', ' ')}:")
            for config_name, lines in results.items():
                if lines and len(lines) > 1:
                    # 跳过表头，取数据行
                    data_lines = [line for line in lines if '|' in line and 'data_size' not in line]
                    print(f"  {config_name}: {len(data_lines)} data points")
                    for line in data_lines[:3]:  # 显示前3个数据点
                        print(f"    {line.strip()}")

        return True

    except subprocess.TimeoutExpired:
        print("HCCL test timed out after 5 minutes")
        return False
    except Exception as e:
        print(f"HCCL test failed: {e}")
        return False


if __name__ == "__main__":
    world_size = 4  # 4张NPU卡

    print("Starting comprehensive NPU distributed environment test...")
    print(f"PyTorch version: {torch.__version__}")
    print(f"torch_npu available: {hasattr(torch, 'npu')}")
    print(f"NPU device count: {torch.npu.device_count()}")

    # 测试1: 基础分布式功能
    print("\n" + "=" * 50)
    print("TEST 1: Basic Distributed Functionality")
    print("=" * 50)

    torch.multiprocessing.spawn(
        test_basic_distributed,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )

    # 测试2: DDP训练
    print("\n" + "=" * 50)
    print("TEST 2: DDP Training")
    print("=" * 50)

    torch.multiprocessing.spawn(
        test_ddp_training,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )

    # 测试3: 性能测试
    print("\n" + "=" * 50)
    print("TEST 3: Performance Test")
    print("=" * 50)

    results = torch.multiprocessing.spawn(
        test_performance,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )

    # 测试4: HCCL专用测试[citation:1]
    print("\n" + "=" * 50)
    print("TEST 4: HCCL Performance Test")
    print("=" * 50)

    hccl_success = run_hccl_test()
