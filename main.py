import click
from ssq.db import init_db, insert_draws, get_all_draws, get_draw_count, get_latest_draw_number, get_next_draw_number
from ssq.scraper import fetch_all, fetch_latest
from ssq import report as rpt


def _handle_error(e: Exception):
    """统一错误输出"""
    click.echo(f"操作失败: {e}", err=True)


@click.group()
def cli():
    """双色球AI预测工具"""
    pass


@cli.command()
def init():
    """初始化：建库 + 抓取全部历史数据"""
    try:
        click.echo("正在初始化数据库...")
        init_db()
        click.echo("正在抓取历史开奖数据（首次可能需要几分钟）...")
        draws = fetch_all()
        count = insert_draws(draws)
        total = get_draw_count()
        click.echo(f"完成！新增 {count} 期，共 {total} 期数据")
    except Exception as e:
        _handle_error(e)


@cli.command()
def update():
    """增量更新最新开奖数据"""
    try:
        init_db()
        click.echo("正在检查最新数据...")
        draws = fetch_latest()
        count = insert_draws(draws)
        total = get_draw_count()
        latest = get_latest_draw_number()
        if count:
            click.echo(f"新增 {count} 期，当前共 {total} 期（最新: {latest}）")
        else:
            click.echo(f"数据已是最新（截至第 {latest} 期，共 {total} 期）")
    except Exception as e:
        _handle_error(e)


@cli.command()
@click.option("--last", default=30, help="分析窗口大小（期数）")
def analyze(last):
    """分析历史数据（冷热号、遗漏、趋势）"""
    try:
        init_db()
        draws = get_all_draws()
        click.echo(rpt.format_analysis(draws, window=last))
    except Exception as e:
        _handle_error(e)


@cli.command()
@click.option("--last", default=10, help="显示最近N期")
def history(last):
    """查看历史开奖记录"""
    try:
        init_db()
        draws = get_all_draws()
        click.echo(rpt.format_history(draws, count=last))
    except Exception as e:
        _handle_error(e)


@cli.command()
def status():
    """查看数据和模型状态"""
    try:
        init_db()
        total = get_draw_count()
        latest = get_latest_draw_number()
        click.echo(rpt.format_status(total, latest))
    except Exception as e:
        _handle_error(e)


@cli.command()
@click.option("--last", default=10, help="显示最近N期复盘")
@click.option("--backfill", default=0, help="用滚动回测写入最近N期验收台账（不进统计）")
def review(last, backfill):
    """查看预测复盘（开奖后自动比对）"""
    try:
        init_db()
        from ssq import review as rv
        draws = get_all_draws()
        if not draws:
            click.echo("暂无数据，请先运行: python main.py init")
            return
        if backfill:
            click.echo(f"正在回测生成 {backfill} 期验收台账...")
            rv.backfill(draws, n=backfill)
        reviewed = rv.review_pending(draws)
        if reviewed:
            click.echo(f"已复盘 {reviewed} 期")
        click.echo(rv.format_reviews(rv.get_prediction_rows(limit=last), limit=last))
    except Exception as e:
        _handle_error(e)


@cli.command()
@click.option("--since", default=None, help="只统计该期号及之后（如 2026150）")
@click.option("--model", default="fused", help="统计口径: fused/baseline/xgboost/lstm")
def stats(since, model):
    """查看预测复盘统计与显著性"""
    try:
        init_db()
        from ssq import review
        draws = get_all_draws()
        if not draws:
            click.echo("暂无数据，请先运行: python main.py init")
            return
        review.review_pending(draws)
        out = review.aggregate_stats(review.get_prediction_rows(limit=2000),
                                     since=since, model=model)
        click.echo(review.format_stats(out, model=model))
    except Exception as e:
        _handle_error(e)


@cli.command()
@click.option("--window", default=150, help="回测窗口期数（默认150）")
@click.option("--apply", is_flag=True, help="通过守门才写入 data/tuning.json")
def optimize(window, apply):
    """候选权重评估与显著性守门"""
    try:
        init_db()
        from ssq import optimize as opt
        click.echo(f"正在滚动回测最近 {window} 期（含 LSTM，可能较慢）...")
        report = opt.run(window=window, apply=apply)
        click.echo(opt.format_report(report))
        if apply and report["adopted"]:
            click.echo("已写入 data/tuning.json")
    except Exception as e:
        _handle_error(e)


@cli.command()
@click.option("--no-train", is_flag=True, help="跳过自动训练")
@click.option("--weights", default=None, help="模型权重，格式: baseline=0.2,xgboost=0.6,lstm=0.2")
def predict(no_train, weights):
    """生成唯一单注预测（红球 Top6 + 蓝球 Top1）"""
    try:
        init_db()
        # 自动检查并抓取缺失的开奖数据
        click.echo("正在检查数据更新...")
        new_draws = fetch_latest()
        new_count = insert_draws(new_draws)
        latest_after = get_latest_draw_number()
        if new_count:
            click.echo(f"新增 {new_count} 期（最新: {latest_after}）")
        else:
            click.echo(f"数据已是最新（第 {latest_after} 期）")

        draws = get_all_draws()
        if len(draws) < 100:
            click.echo("数据不足（需至少100期），请先运行: python main.py init")
            return

        # 解析权重
        w = None
        if weights:
            w = {}
            for pair in weights.split(","):
                k, v = pair.strip().split("=")
                w[k.strip()] = float(v)

        from ssq.predictor import Predictor
        from ssq import review
        from ssq.tuning import load_tuning, resolve_weights
        if not no_train:
            click.echo("正在加载/训练模型...")
        red_w, blue_w = resolve_weights(w, load_tuning())
        p = Predictor(draws, weights=red_w, blue_weights=blue_w)
        click.echo(f"融合权重: 红 {red_w or '默认'} | 蓝 {blue_w or '默认'}")
        p.load_or_train()
        reviewed = review.review_pending(draws)
        if reviewed:
            click.echo(f"已复盘 {reviewed} 期预测")
        detail = p.predict_detail()
        preds = detail["recommendations"]
        next_no = get_next_draw_number()
        click.echo(rpt.format_prediction_single(preds[0], next_no))
        from ssq.config import MODEL_VERSION, FEATURE_VERSION, FUSION_CONFIG_VERSION, TRAINING_CONFIG_VERSION
        review.save_prediction(next_no, "live", {
            "weights": p.ensemble.weights,
            "blue_weights": p.ensemble.blue_weights,
            "trained_on": draws[-1]["draw_no"],
            "model_version": MODEL_VERSION,
            "feature_version": FEATURE_VERSION,
            "training_config_version": TRAINING_CONFIG_VERSION,
            "fusion_config_version": FUSION_CONFIG_VERSION,
            "run_id": f"local-live:{next_no}:{draws[-1]['draw_no']}",
        }, detail)
        click.echo(f"已记录预测台账（目标第 {next_no} 期，唯一单注）")
    except Exception as e:
        _handle_error(e)


@cli.command()
def train():
    """训练/重训预测模型"""
    try:
        init_db()
        draws = get_all_draws()
        if len(draws) < 100:
            click.echo("数据不足（需至少100期），请先运行: python main.py init")
            return
        from ssq.predictor import Predictor
        click.echo("正在训练模型...")
        p = Predictor(draws)
        p.train()
        click.echo("模型训练完成")
    except Exception as e:
        _handle_error(e)


@cli.command()
@click.option("--trials", default=50, help="搜索轮数（默认50）")
def tune(trials):
    """用 Optuna 搜索 XGBoost 最优超参数"""
    try:
        init_db()
        draws = get_all_draws()
        if len(draws) < 100:
            click.echo("数据不足（需至少100期），请先运行: python main.py init")
            return
        try:
            import optuna  # noqa: F401
        except ImportError:
            click.echo("请先安装 optuna: pip install optuna")
            return
        from ssq.predictor import Predictor
        click.echo(f"正在搜索最优超参数（{trials}轮）...")
        p = Predictor(draws)
        best = p.tune(n_trials=trials)
        click.echo(f"\n最优参数: {best}")
        click.echo("正在用最优参数重训模型...")
        from xgboost import XGBClassifier
        # 用最优参数重新训练
        p.xgb = type(p.xgb)()
        # 注入最优参数到 XGBPredictor
        p.xgb._best_params = best
        p.train()
        click.echo("超参优化完成")
    except Exception as e:
        _handle_error(e)


if __name__ == "__main__":
    cli()
