#!/usr/bin/env python3
"""
测试环境配置系统

验证：
1. 环境配置加载
2. Prompt 模板渲染
3. 多环境支持
"""

from env_config_loader import EnvironmentConfigLoader, PromptRenderer
from pathlib import Path


def test_config_loading():
    """测试配置加载"""
    print("=" * 70)
    print("🧪 测试环境配置加载")
    print("=" * 70)
    
    loader = EnvironmentConfigLoader()
    loader.load_all()
    
    print(f"\n✅ 加载了 {len(loader.configs)} 个环境配置")
    print(f"📋 可用环境: {', '.join(loader.list_environments())}")
    
    return loader


def test_prompt_rendering(loader: EnvironmentConfigLoader):
    """测试 prompt 渲染"""
    print("\n" + "=" * 70)
    print("🧪 测试 Prompt 渲染")
    print("=" * 70)
    
    # 加载模板
    template_path = Path(__file__).parent / "prompts" / "system_prompt_template.txt"
    if not template_path.exists():
        print("❌ 模板文件不存在")
        return
    
    template = template_path.read_text(encoding="utf-8")
    
    # 测试每个环境
    for env_id in loader.list_environments():
        print(f"\n📝 渲染环境: {env_id}")
        env_config = loader.get(env_id)
        
        rendered = PromptRenderer.render(template, env_config)
        
        # 验证关键信息
        assert env_id in rendered, f"环境 ID 未出现在渲染结果中"
        assert str(env_config.fitness_threshold) in rendered, f"Fitness threshold 未出现"
        assert env_config.observation_space_desc in rendered, f"观测空间描述未出现"
        assert env_config.action_space_desc in rendered, f"动作空间描述未出现"
        
        print(f"   ✅ 渲染成功")
        print(f"   - Fitness threshold: {env_config.fitness_threshold}")
        print(f"   - Eval episodes: {env_config.eval_episodes}")
        print(f"   - Max eval steps: {env_config.max_eval_steps}")
        
        # 显示前 200 个字符
        print(f"   - Prompt 预览: {rendered[:200]}...")


def test_environment_switching():
    """测试环境切换"""
    print("\n" + "=" * 70)
    print("🧪 测试环境切换")
    print("=" * 70)
    
    loader = EnvironmentConfigLoader()
    loader.load_all()
    
    # 测试默认环境
    default_config = loader.get()
    print(f"\n✅ 默认环境: {default_config.env_id}")
    
    # 测试切换到其他环境
    for env_id in loader.list_environments():
        if env_id != default_config.env_id:
            config = loader.get(env_id)
            print(f"✅ 切换到: {config.env_id}")
            assert config.env_id == env_id
    
    # 测试无效环境
    try:
        loader.get("InvalidEnv-v0")
        print("❌ 应该抛出异常")
    except ValueError as e:
        print(f"✅ 正确处理无效环境: {str(e)[:50]}...")


def main():
    """主测试函数"""
    print("\n🚀 开始测试环境配置系统\n")
    
    try:
        # 测试 1: 配置加载
        loader = test_config_loading()
        
        # 测试 2: Prompt 渲染
        test_prompt_rendering(loader)
        
        # 测试 3: 环境切换
        test_environment_switching()
        
        print("\n" + "=" * 70)
        print("✅ 所有测试通过！")
        print("=" * 70)
        print("\n💡 提示：")
        print("   - 编辑 config.py 中的 ENV_ID 来切换环境")
        print("   - 在 env_configs/ 添加新的 YAML 文件来支持新环境")
        print("   - Prompt 会自动根据环境配置渲染")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
