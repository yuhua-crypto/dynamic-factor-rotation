"""
动态因子轮动策略 — 主流程
==========================
完整的量化策略研究流程:
1. 数据获取 → 2. 数据清洗 → 3. 因子计算 → 4. 因子评价
→ 5. 市场状态识别 → 6. 因子记忆构建 → 7. 模型训练
→ 8. 因子权重预测 → 9. 回测 → 10. 绩效分析与归因

使用方法:
    python -m src.main          # 运行完整流程
    python -m src.main --step 1  # 仅运行数据下载
"""

import sys
import os
import argparse
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# 将项目根目录加入 path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="动态因子轮动策略")
    parser.add_argument("--step", type=int, default=0,
                       help="运行到第几步 (0=全部)")
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="配置文件路径")
    parser.add_argument("--skip-data", action="store_true",
                       help="跳过数据下载")
    parser.add_argument("--model-only", action="store_true",
                       help="仅运行模型训练和回测")
    args = parser.parse_args()

    print("=" * 70)
    print("  动态因子轮动策略 — Dynamic Factor Rotation Strategy")
    print("  市场状态驱动 + 注意力机制 + 因子择时")
    print("=" * 70)

    # ============================================================
    # Step 1: 数据获取
    # ============================================================
    if (args.step == 0 or args.step >= 1) and not args.skip_data:
        print("\n[Step 1/10] 数据获取...")
        from src.data.fetcher import DataFetcher

        fetcher = DataFetcher(args.config)
        raw_data = fetcher.fetch_all()
        print(f"  获取 {len(raw_data)} 类数据")

        if args.step == 1:
            return raw_data

    # ============================================================
    # Step 2: 数据清洗
    # ============================================================
    if args.step == 0 or args.step >= 2:
        print("\n[Step 2/10] 数据清洗...")
        from src.data.cleaner import DataCleaner

        # 尝试加载缓存数据
        if args.skip_data:
            raw_data = _load_raw_data()

        cleaner = DataCleaner(args.config)
        processed = cleaner.process(raw_data)

        if args.step == 2:
            return processed

    # ============================================================
    # Step 3: 股票池管理
    # ============================================================
    if args.step == 0 or args.step >= 3:
        print("\n[Step 3/10] 股票池构建...")
        from src.data.universe import StockUniverse

        universe = StockUniverse(args.config)
        universe_data = universe.filter(
            processed.get("daily_clean", pd.DataFrame()),
            processed.get("industry_clean"),
            processed.get("index_clean"),
        )

        if args.step == 3:
            return universe_data

    # ============================================================
    # Step 4: 因子计算
    # ============================================================
    if args.step == 0 or args.step >= 4:
        print("\n[Step 4/10] 因子计算...")
        from src.factors.registry import FactorRegistry

        registry = FactorRegistry(args.config)
        registry.print_summary()

        # 准备行业映射
        industry_map = None
        if "industry_clean" in processed:
            ind_df = processed["industry_clean"]
            if "code" in ind_df.columns and "industry_sw1" in ind_df.columns:
                industry_map = ind_df.set_index("code")["industry_sw1"]

        factors_df = registry.compute_all(
            universe_data, industry_map
        )

        # 质量检查
        quality = registry.quality_check(factors_df)
        if quality["warnings"]:
            print("\n数据质量警告:")
            for w in quality["warnings"]:
                print(f"  ⚠ {w}")

        if args.step == 4:
            return factors_df, registry

    # ============================================================
    # Step 5: 因子评价
    # ============================================================
    if args.step == 0 or args.step >= 5:
        print("\n[Step 5/10] 因子评价...")
        from src.evaluation.ic_analysis import ICAnalyzer, print_ic_report
        from src.evaluation.layer_analysis import LayerAnalyzer
        from src.evaluation.factor_corr import FactorCorrelation
        from src.evaluation.fama_macbeth import FamaMacBeth

        # 准备前向收益
        daily = processed.get("daily_clean", universe_data)
        if "ret" in daily.columns:
            forward_ret = daily.groupby("code")["ret"].shift(-21)  # 前向1月收益
            forward_ret.index = daily.set_index(["code", "date"]).index
        else:
            forward_ret = None

        # IC分析
        ic_analyzer = ICAnalyzer()
        ic_results = ic_analyzer.analyze_all_factors(factors_df, forward_ret)
        print_ic_report(ic_results)

        # 分层分析
        layer_analyzer = LayerAnalyzer(n_groups=5)
        layer_results = layer_analyzer.analyze_all_factors(factors_df, forward_ret)

        # 相关性分析
        corr_analyzer = FactorCorrelation()
        corr_report = corr_analyzer.full_report(factors_df)

        # Fama-MacBeth
        fm = FamaMacBeth()
        fm_results = fm.multi_factor(factors_df, forward_ret)
        fm.print_report(fm_results)

        if args.step == 5:
            return ic_results, layer_results, corr_report, fm_results

    # ============================================================
    # Step 6: 市场状态识别 (核心创新)
    # ============================================================
    if args.step == 0 or args.step >= 6:
        print("\n[Step 6/10] 市场状态识别 (核心创新)...")
        from src.regime.market_state import MarketStateFeatures
        from src.regime.regime_detector import RegimeDetector

        # 构建市场状态特征
        ms_features = MarketStateFeatures(args.config)
        index_data = processed.get("index_clean", pd.DataFrame())
        market_features = ms_features.build_features(
            index_data,
            universe_data,
            processed.get("risk_free_clean"),
        )
        print(f"  市场状态特征: {market_features.shape}")

        # HMM状态识别
        detector = RegimeDetector(args.config)
        regime_labels = detector.fit_predict(market_features)

        if args.step == 6:
            return market_features, regime_labels, detector

    # ============================================================
    # Step 7: 因子记忆与拥挤度 (核心创新)
    # ============================================================
    if args.step == 0 or args.step >= 7:
        print("\n[Step 7/10] 因子记忆与拥挤度 (核心创新)...")
        from src.regime.factor_memory import FactorMemory
        from src.regime.crowding import CrowdingMonitor

        # 因子记忆
        memory_builder = FactorMemory(args.config)
        factor_memory_df = memory_builder.build_memory(
            factors_df, universe_data
        )
        factor_memory_norm = memory_builder.normalize_memory(factor_memory_df)

        # 因子拥挤度
        crowding_monitor = CrowdingMonitor(args.config)
        crowding_df = crowding_monitor.compute_crowding(
            factors_df, universe_data
        )

        if args.step == 7:
            return factor_memory_norm, crowding_df

    # ============================================================
    # Step 8: 因子权重 (等权基线)
    # ============================================================
    if args.step == 0 or args.step >= 8:
        print("\n[Step 8/10] 因子权重 — 等权基线...")
        available_factors = [f for f in registry.factor_names if f in factors_df.columns]
        n_factors = len(available_factors)
        # 等权: 每期所有因子权重相同
        dates_for_w = sorted(market_features.index)
        factor_weights = pd.DataFrame(
            [np.ones(n_factors) / n_factors] * len(dates_for_w),
            index=pd.to_datetime(dates_for_w),
            columns=available_factors
        )
        print(f"  因子权重: {factor_weights.shape[0]} 期 × {factor_weights.shape[1]} 因子 (等权)")

        if args.step == 8:
            return factor_weights

    # ============================================================
    # Step 9: 回测
    # ============================================================
    if args.step == 0 or args.step >= 9:
        print("\n[Step 9/10] 回测...")
        from src.backtest.engine import BacktestEngine

        engine = BacktestEngine(args.config)

        # 生成复合得分 (因子值 × 因子权重)
        factor_weights = _get_or_compute_weights()
        composite_scores = _compute_composite_scores(factors_df, factor_weights)

        # 准备基准收益
        benchmark_returns = _get_benchmark_returns(processed)

        # ---- 简化回测: 直接计算组合表现 ----
        print("  计算回测收益...")
        ret_series = universe_data.set_index(["code", "date"])["close"].groupby("code").pct_change()

        # 提取日期: 处理单层/多层Index
        if isinstance(composite_scores.index, pd.MultiIndex):
            score_dates = pd.to_datetime(composite_scores.index.get_level_values(1).unique())
        else:
            score_dates = pd.to_datetime(sorted(composite_scores.index.unique()))

        print(f"  回测日期: {len(score_dates)}")

        monthly_rets = {}
        for d in score_dates[::21]:  # 约每月
            d = pd.Timestamp(d)
            if isinstance(composite_scores.index, pd.MultiIndex):
                try:
                    stock_scores = composite_scores.xs(d, level=1)
                except KeyError:
                    continue
            else:
                stock_scores = composite_scores.loc[d] if d in composite_scores.index else None
                if stock_scores is None:
                    continue

            top_n = min(60, len(stock_scores) if hasattr(stock_scores, '__len__') else 0)
            if top_n < 10:
                continue
            top = stock_scores.nlargest(top_n)
            weights = pd.Series(1.0 / top_n, index=top.index)

            fwd_mask = (ret_series.index.get_level_values("date") > d) & \
                       (ret_series.index.get_level_values("date") <= d + pd.Timedelta(days=30))
            fwd_rets = ret_series[fwd_mask].groupby("code").sum()
            port_ret = sum(weights.get(c, 0) * fwd_rets.get(c, 0) for c in weights.index)
            monthly_rets[d] = port_ret

        if monthly_rets:
            port_returns = pd.Series(monthly_rets).sort_index()
            port_nav = (1 + port_returns).cumprod()
            bench_returns_aligned = benchmark_returns.reindex(port_returns.index, method="ffill") if benchmark_returns is not None else None
            bench_nav = (1 + bench_returns_aligned).cumprod() if bench_returns_aligned is not None else None

            # 指标
            total_ret = port_nav.iloc[-1] - 1
            n_years = len(port_returns) / 12.0
            ann_ret = (1 + total_ret) ** (1 / max(n_years, 0.5)) - 1
            ann_vol = port_returns.std() * np.sqrt(12)
            sharpe = (ann_ret - 0.025) / ann_vol if ann_vol > 0 else 0
            max_dd = ((port_nav - port_nav.cummax()) / port_nav.cummax()).min()

            print(f"\n  === 回测结果 (等权因子组合) ===")
            print(f"  总收益: {total_ret:.2%}")
            print(f"  年化收益: {ann_ret:.2%}")
            print(f"  年化波动: {ann_vol:.2%}")
            print(f"  Sharpe: {sharpe:.3f}")
            print(f"  最大回撤: {max_dd:.2%}")
            print(f"  调仓次数: {len(port_returns)}")
        else:
            port_returns, port_nav, bench_nav = None, None, None
            print("  回测无有效数据")

        if args.step == 9:
            return composite_scores, port_returns

    # ============================================================
    # Step 10: 绩效分析与报告
    # ============================================================
    print("\n[Step 10/10] 绩效分析与报告生成...")
    from src.analysis.report import ReportGenerator
    report = ReportGenerator(args.config)

    if port_returns is not None:
        # 保存回测数据
        pd.DataFrame({
            "return": port_returns,
            "nav": port_nav
        }).to_csv(report.tables_dir / "backtest_summary.csv")

        # 生成Markdown报告
        report.generate_summary_markdown(
            {"nav": port_nav, "returns": pd.DataFrame({"net_return": port_returns})},
            ic_results, {}
        )
    else:
        # 即使无回测，也生成报告
        report.generate_summary_markdown(
            {"returns": pd.DataFrame(), "nav": pd.Series([1.0])},
            ic_results, {}
        )

    print("\n" + "=" * 70)
    print("  完整流程完成!")
    print("  输出文件:")
    print(f"    图表: {report.figures_dir}")
    print(f"    表格: {report.tables_dir}")
    print(f"    报告: SUMMARY.md")
    print("=" * 70)


# ============================================================
# 辅助函数
# ============================================================

def _load_raw_data():
    """加载缓存的原始数据"""
    raw_dir = Path("data/raw")
    # 文件名 → 期望键名 映射
    key_map = {
        "daily_all": "daily",
        "index_daily": "index_daily",
        "financial": "financial",
        "industry": "industry",
        "risk_free": "risk_free",
    }
    raw_data = {}
    for f in raw_dir.glob("*.parquet"):
        key = key_map.get(f.stem, f.stem)
        raw_data[key] = pd.read_parquet(f)
    return raw_data


def _compute_composite_scores(factors_df, factor_weights):
    """计算复合得分 — 返回 Series: MultiIndex [date, code]"""
    if factor_weights is None or factor_weights.empty:
        return pd.Series(dtype=float)

    factor_weights.index = pd.to_datetime(factor_weights.index)
    all_dates = pd.to_datetime(factors_df.index.get_level_values("date").unique())
    scores = {}
    for date in factor_weights.index:
        # 取最近的交易日
        valid = all_dates[all_dates <= date]
        if len(valid) == 0:
            continue
        nearest_date = valid[-1]
        cross = factors_df.xs(nearest_date, level="date")
        weights = factor_weights.loc[date]
        common = [f for f in weights.index if f in cross.columns]
        if common:
            s = (cross[common] * weights[common]).sum(axis=1)
            for code, val in s.items():
                scores[(code, pd.Timestamp(nearest_date))] = val

    if not scores:
        return pd.Series(dtype=float)
    result = pd.Series(scores)
    result.index = pd.MultiIndex.from_tuples(result.index, names=["code", "date"])
    return result


def _get_benchmark_returns(processed):
    """获取基准日收益"""
    index_data = processed.get("index_clean", pd.DataFrame())
    if "CSI500" in index_data.get("index_name", []).values:
        bench = index_data[index_data["index_name"] == "CSI500"]
        bench = bench.set_index("date")["close"].pct_change().dropna()
        return bench
    return None


def _get_or_compute_weights():
    """获取或计算因子权重"""
    weights_path = Path("outputs/tables/factor_weights.csv")
    if weights_path.exists():
        df = pd.read_csv(weights_path, index_col=0, parse_dates=True)
        return df
    return None


if __name__ == "__main__":
    main()
