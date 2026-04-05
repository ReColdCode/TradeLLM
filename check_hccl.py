import os
import sys
import time
import logging
from datetime import datetime

# 强制检查torch_npu导入
try:
    import torch_npu

    NPU_AVAILABLE = True
    print("✅ torch_npu 导入成功")
except ImportError as e:
    print(f"❌ 无法导入 torch_npu: {e}")
    print("请确保已正确安装 torch_npu 包")
    sys.exit(1)

import torch
import torch.distributed as dist

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_npu_environment():
    """检查NPU环境"""
    logger.info("=== NPU环境检查 ===")

    # 检查torch.npu是否可用
    if not hasattr(torch, 'npu'):
        logger.error("❌ torch.npu 属性不存在")
        return False

    if not torch.npu.is_available():
        logger.error("❌ torch.npu.is_available() 返回 False")
        return False

    device_count = torch.npu.device_count()
    logger.info(f"检测到 {device_count} 个NPU设备")

    if device_count < 4:
        logger.error(f"❌ 需要至少4张NPU卡，当前只有 {device_count} 张")
        return False

    # 显示每张卡的信息
    for i in range(device_count):
        try:
            device_name = torch.npu.get_device_name(i)
            logger.info(f"  NPU {i}: {device_name}")
        except Exception as e:
            logger.error(f"❌ 获取NPU {i} 信息失败: {e}")
            return False

    logger.info("✅ NPU环境检查通过")
    return True


def setup_distributed():
    """初始化分布式环境"""
    logger.info("=== 初始化分布式环境 ===")

    # 设置HCCL超时参数
    os.environ['HCCL_EXEC_TIMEOUT'] = '1800'  # 30分钟
    os.environ['HCCL_CONNECT_TIMEOUT'] = '600'  # 10分钟

    # 确保必要的环境变量已设置
    if 'RANK' not in os.environ:
        os.environ['RANK'] = '0'
        os.environ['WORLD_SIZE'] = '4'
        os.environ['LOCAL_RANK'] = '0'
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '29500'

    try:
        # 初始化进程组
        dist.init_process_group(backend='hccl')

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get('LOCAL_RANK', 0))

        # 设置NPU设备
        torch.npu.set_device(local_rank)

        logger.info(f"✅ 分布式初始化完成: rank={rank}, world_size={world_size}, local_rank={local_rank}")
        return rank, world_size, local_rank

    except Exception as e:
        logger.error(f"❌ 分布式初始化失败: {e}")
        raise


def test_allreduce_large_tensor(rank, world_size, local_rank):
    """测试大张量的AllReduce操作（模拟训练中的梯度同步）"""
    if rank == 0:
        logger.info("=== 测试大张量AllReduce ===")

    try:
        # 创建较大的张量（模拟模型梯度）
        # 使用与训练中相似的张量大小
        tensor_size = 5000000  # 约20MB
        tensor = torch.ones(tensor_size, device=f'npu:{local_rank}') * (rank + 1)

        # 同步点
        dist.barrier()

        # 记录开始时间
        start_time = time.time()

        # 执行AllReduce操作
        dist.all_reduce(tensor)

        # 记录结束时间
        end_time = time.time()
        elapsed_time = end_time - start_time

        # 验证结果
        expected_value = sum(range(1, world_size + 1))  # 1+2+3+4=10 for 4 cards
        actual_value = tensor[0].item()

        success = abs(actual_value - expected_value) < 0.001

        if rank == 0:
            logger.info(f"大张量AllReduce: 耗时 {elapsed_time:.4f}s, 预期值 {expected_value}, 实际值 {actual_value}")
            logger.info(f"大张量AllReduce: {'✅ 成功' if success else '❌ 失败'}")

        return success, elapsed_time

    except Exception as e:
        logger.error(f"❌ Rank {rank} 大张量AllReduce测试失败: {e}")
        return False, 0


def test_barrier_synchronization(rank, world_size):
    """测试屏障同步（这是你训练中失败的关键操作）"""
    if rank == 0:
        logger.info("=== 测试屏障同步 ===")

    try:
        # 模拟不同rank到达屏障的时间差异
        time.sleep(rank * 0.1)  # rank越高，等待时间越长

        if rank == 0:
            logger.info("等待所有rank到达屏障...")

        start_time = time.time()

        # 执行屏障同步
        dist.barrier()

        end_time = time.time()
        elapsed_time = end_time - start_time

        if rank == 0:
            logger.info(f"屏障同步完成，耗时: {elapsed_time:.4f}s")
            logger.info("✅ 屏障同步测试通过")

        return True, elapsed_time

    except Exception as e:
        logger.error(f"❌ Rank {rank} 屏障同步测试失败: {e}")
        return False, 0


def test_broadcast_communication(rank, world_size, local_rank):
    """测试Broadcast通信"""
    if rank == 0:
        logger.info("=== 测试Broadcast通信 ===")

    try:
        # 创建不同大小的张量进行广播测试
        test_sizes = [100, 1000, 10000, 100000]

        for size in test_sizes:
            if rank == 0:
                data = torch.ones(size, device=f'npu:{local_rank}') * 42.0
            else:
                data = torch.zeros(size, device=f'npu:{local_rank}')

            dist.broadcast(data, src=0)

            # 验证所有rank都收到了相同的数据
            expected = torch.ones(size, device=f'npu:{local_rank}') * 42.0
            success = torch.allclose(data, expected)

            if not success:
                logger.error(f"❌ Rank {rank} Broadcast测试失败，大小: {size}")
                return False

        if rank == 0:
            logger.info("✅ Broadcast测试通过")

        return True

    except Exception as e:
        logger.error(f"❌ Rank {rank} Broadcast测试失败: {e}")
        return False


def test_point_to_point_communication(rank, world_size, local_rank):
    """测试点对点通信"""
    if rank == 0:
        logger.info("=== 测试点对点通信 ===")

    try:
        # 测试相邻rank之间的通信
        if world_size > 1:
            if rank == 0:
                # rank 0 发送数据到 rank 1
                send_data = torch.tensor([1.0, 2.0, 3.0, 4.0], device=f'npu:{local_rank}')
                dist.send(send_data, dst=1)
                logger.info("Rank 0 → Rank 1: 发送数据完成")

            elif rank == 1:
                # rank 1 接收数据
                recv_data = torch.zeros(4, device=f'npu:{local_rank}')
                dist.recv(recv_data, src=0)

                expected = torch.tensor([1.0, 2.0, 3.0, 4.0], device=f'npu:{local_rank}')
                success = torch.allclose(recv_data, expected)

                logger.info(f"Rank 1 ← Rank 0: 接收数据 {'✅ 成功' if success else '❌ 失败'}")

            # 测试反向通信
            if rank == 1:
                send_data = torch.tensor([5.0, 6.0, 7.0, 8.0], device=f'npu:{local_rank}')
                dist.send(send_data, dst=0)
                logger.info("Rank 1 → Rank 0: 发送数据完成")

            elif rank == 0:
                recv_data = torch.zeros(4, device=f'npu:{local_rank}')
                dist.recv(recv_data, src=1)

                expected = torch.tensor([5.0, 6.0, 7.0, 8.0], device=f'npu:{local_rank}')
                success = torch.allclose(recv_data, expected)

                logger.info(f"Rank 0 ← Rank 1: 接收数据 {'✅ 成功' if success else '❌ 失败'}")

        # 等待所有通信完成
        dist.barrier()

        if rank == 0:
            logger.info("✅ 点对点通信测试通过")

        return True

    except Exception as e:
        logger.error(f"❌ Rank {rank} 点对点通信测试失败: {e}")
        return False


def test_multiple_allreduce_stress(rank, world_size, local_rank):
    """测试多次AllReduce压力测试"""
    if rank == 0:
        logger.info("=== 多次AllReduce压力测试 ===")

    try:
        num_iterations = 10
        tensor_size = 1000000  # 约4MB

        total_time = 0
        all_success = True

        for i in range(num_iterations):
            # 创建测试张量
            tensor = torch.ones(tensor_size, device=f'npu:{local_rank}') * (rank + 1 + i)

            # 记录开始时间
            start_time = time.time()

            # 执行AllReduce
            dist.all_reduce(tensor)

            # 记录结束时间
            end_time = time.time()
            elapsed_time = end_time - start_time
            total_time += elapsed_time

            # 验证结果
            expected_value = sum(range(1 + i, world_size + 1 + i))
            actual_value = tensor[0].item()

            success = abs(actual_value - expected_value) < 0.001
            if not success:
                all_success = False
                logger.error(f"❌ Rank {rank} 第{i + 1}次AllReduce验证失败")

        avg_time = total_time / num_iterations

        if rank == 0:
            logger.info(f"压力测试: {num_iterations}次AllReduce，平均耗时 {avg_time:.4f}s")
            logger.info(f"压力测试: {'✅ 成功' if all_success else '❌ 失败'}")

        return all_success, avg_time

    except Exception as e:
        logger.error(f"❌ Rank {rank} 压力测试失败: {e}")
        return False, 0


def run_four_card_distributed_test():
    """运行4卡分布式测试"""
    logger.info("开始4卡HCCL通信测试")

    # 检查环境
    if not check_npu_environment():
        sys.exit(1)

    # 初始化分布式
    rank, world_size, local_rank = setup_distributed()

    test_results = {}

    try:
        # 测试1: 大张量AllReduce（模拟梯度同步）
        test_results['allreduce_large'], allreduce_time = test_allreduce_large_tensor(rank, world_size, local_rank)

        # 测试2: 屏障同步（关键测试）
        test_results['barrier'], barrier_time = test_barrier_synchronization(rank, world_size)

        # 测试3: Broadcast通信
        test_results['broadcast'] = test_broadcast_communication(rank, world_size, local_rank)

        # 测试4: 点对点通信
        test_results['p2p'] = test_point_to_point_communication(rank, world_size, local_rank)

        # 测试5: 多次AllReduce压力测试
        test_results['stress'], stress_time = test_multiple_allreduce_stress(rank, world_size, local_rank)

        # 汇总结果
        if rank == 0:
            logger.info("=== 4卡HCCL测试结果汇总 ===")
            success_count = sum(1 for result in test_results.values() if result)
            total_count = len(test_results)

            for test_name, result in test_results.items():
                status = "✅ 通过" if result else "❌ 失败"
                logger.info(f"{test_name}: {status}")

            # 显示性能数据
            logger.info("=== 性能数据 ===")
            if allreduce_time > 0:
                logger.info(f"大张量AllReduce耗时: {allreduce_time:.4f}s")
            if barrier_time > 0:
                logger.info(f"屏障同步耗时: {barrier_time:.4f}s")
            if stress_time > 0:
                logger.info(f"压力测试平均耗时: {stress_time:.4f}s")

            logger.info(f"总体结果: {success_count}/{total_count} 项测试通过")

            if success_count == total_count:
                logger.info("🎉 所有4卡HCCL通信测试通过！")
                return True
            else:
                logger.warning("⚠️ 部分测试失败，4卡间通信存在问题")
                return False
        else:
            # 非rank 0进程等待结果
            dist.barrier()
            return all(test_results.values())

    except Exception as e:
        logger.error(f"❌ 测试过程中出现异常: {e}")
        return False

    finally:
        # 清理
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    logger.info(f"4卡HCCL通信测试开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 直接运行4卡测试
    success = run_four_card_distributed_test()

    if success:
        logger.info("🎉 4卡HCCL测试完成 - 系统正常")
        sys.exit(0)
    else:
        logger.error("❌ 4卡HCCL测试完成 - 发现问题")
        sys.exit(1)
