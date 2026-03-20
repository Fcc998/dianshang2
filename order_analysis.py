import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

def generate_order_data(n_orders=2000):
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 1, 31)
    
    categories = ['电子产品', '服装鞋帽', '食品饮料', '家居用品', '美妆护肤', '图书文具']
    category_weights = [0.15, 0.25, 0.20, 0.18, 0.12, 0.10]
    
    category_price_ranges = {
        '电子产品': (200, 3000),
        '服装鞋帽': (50, 500),
        '食品饮料': (10, 200),
        '家居用品': (30, 800),
        '美妆护肤': (50, 600),
        '图书文具': (10, 150)
    }
    
    orders = []
    for i in range(n_orders):
        order_id = f'ORD{str(i+1).zfill(6)}'
        user_id = f'U{str(np.random.randint(1, 501)).zfill(4)}'
        
        category = np.random.choice(categories, p=category_weights)
        price_range = category_price_ranges[category]
        amount = round(np.random.uniform(price_range[0], price_range[1]), 2)
        
        random_days = np.random.randint(0, 31)
        random_seconds = np.random.randint(0, 86400)
        payment_time = start_date + timedelta(days=random_days, seconds=random_seconds)
        
        orders.append({
            '订单ID': order_id,
            '用户ID': user_id,
            '支付金额': amount,
            '支付时间': payment_time,
            '商品类别': category
        })
    
    return pd.DataFrame(orders)

def analyze_daily_sales(df):
    df['日期'] = df['支付时间'].dt.date
    daily_sales = df.groupby('日期').agg({
        '支付金额': 'sum',
        '订单ID': 'count'
    }).reset_index()
    daily_sales.columns = ['日期', '成交额', '订单数']
    daily_sales['日期'] = pd.to_datetime(daily_sales['日期'])
    daily_sales = daily_sales.sort_values('日期')
    
    daily_sales['环比增长率'] = daily_sales['成交额'].pct_change() * 100
    daily_sales['环比增长率'] = daily_sales['环比增长率'].round(2)
    
    return daily_sales

def analyze_category_sales(df):
    category_sales = df.groupby('商品类别')['支付金额'].sum().reset_index()
    category_sales.columns = ['商品类别', '成交额']
    category_sales['占比'] = (category_sales['成交额'] / category_sales['成交额'].sum() * 100).round(2)
    category_sales = category_sales.sort_values('成交额', ascending=False)
    
    return category_sales

def analyze_high_value_users(df):
    user_spending = df.groupby('用户ID')['支付金额'].sum().reset_index()
    user_spending.columns = ['用户ID', '总消费金额']
    
    total_users = len(user_spending)
    high_value_users = len(user_spending[user_spending['总消费金额'] >= 500])
    high_value_ratio = round(high_value_users / total_users * 100, 2)
    
    return {
        '总用户数': total_users,
        '高消费用户数': high_value_users,
        '高消费用户占比': high_value_ratio,
        '用户消费明细': user_spending
    }

def create_visualizations(daily_sales, category_sales, user_analysis):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('电商订单数据分析报告', fontsize=18, fontweight='bold', y=0.98)
    
    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()
    
    bars = ax1.bar(daily_sales['日期'], daily_sales['成交额'], color='steelblue', alpha=0.7, label='成交额')
    line = ax1_twin.plot(daily_sales['日期'], daily_sales['环比增长率'], 
                         color='red', marker='o', linewidth=2, markersize=4, label='环比增长率')
    
    ax1.set_xlabel('日期', fontsize=12)
    ax1.set_ylabel('成交额 (元)', fontsize=12, color='steelblue')
    ax1_twin.set_ylabel('环比增长率 (%)', fontsize=12, color='red')
    ax1.set_title('每日成交额与环比增长率', fontsize=14, fontweight='bold')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    ax1.legend(loc='upper left')
    ax1_twin.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    colors = plt.cm.Set3(np.linspace(0, 1, len(category_sales)))
    wedges, texts, autotexts = ax2.pie(category_sales['占比'], 
                                        labels=category_sales['商品类别'],
                                        autopct='%1.1f%%',
                                        colors=colors,
                                        explode=[0.05]*len(category_sales),
                                        shadow=True)
    ax2.set_title('各商品类别成交额占比', fontsize=14, fontweight='bold')
    
    ax3 = axes[1, 0]
    bars = ax3.barh(category_sales['商品类别'], category_sales['成交额'], color=colors)
    ax3.set_xlabel('成交额 (元)', fontsize=12)
    ax3.set_ylabel('商品类别', fontsize=12)
    ax3.set_title('各商品类别成交额对比', fontsize=14, fontweight='bold')
    
    for i, (bar, value) in enumerate(zip(bars, category_sales['成交额'])):
        ax3.text(value + 500, bar.get_y() + bar.get_height()/2, 
                f'¥{value:,.0f}', va='center', fontsize=10)
    ax3.grid(True, alpha=0.3, axis='x')
    
    ax4 = axes[1, 1]
    user_spending = user_analysis['用户消费明细']
    
    bins = [0, 100, 300, 500, 1000, float('inf')]
    labels = ['<100元', '100-300元', '300-500元', '500-1000元', '≥1000元']
    user_spending['消费区间'] = pd.cut(user_spending['总消费金额'], bins=bins, labels=labels)
    spending_dist = user_spending['消费区间'].value_counts().sort_index()
    
    colors_bar = ['#ff9999', '#ffcc99', '#ffff99', '#99ff99', '#99ccff']
    bars = ax4.bar(spending_dist.index, spending_dist.values, color=colors_bar, edgecolor='black')
    ax4.set_xlabel('消费区间', fontsize=12)
    ax4.set_ylabel('用户数量', fontsize=12)
    ax4.set_title('用户消费金额分布', fontsize=14, fontweight='bold')
    
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}人',
                ha='center', va='bottom', fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig

def print_analysis_report(daily_sales, category_sales, user_analysis):
    print("=" * 70)
    print("                    电商订单数据分析报告")
    print("=" * 70)
    
    print("\n【一、每日成交额与环比增长率分析】")
    print("-" * 70)
    print(f"{'日期':<12} {'成交额(元)':<15} {'订单数':<10} {'环比增长率':<12}")
    print("-" * 70)
    for _, row in daily_sales.iterrows():
        growth = f"{row['环比增长率']:.2f}%" if pd.notna(row['环比增长率']) else "-"
        print(f"{row['日期'].strftime('%Y-%m-%d'):<12} {row['成交额']:>12,.2f} {row['订单数']:>10} {growth:>12}")
    
    print(f"\n统计周期内总成交额: ¥{daily_sales['成交额'].sum():,.2f}")
    print(f"日均成交额: ¥{daily_sales['成交额'].mean():,.2f}")
    print(f"最高单日成交额: ¥{daily_sales['成交额'].max():,.2f}")
    print(f"最低单日成交额: ¥{daily_sales['成交额'].min():,.2f}")
    
    print("\n【二、各商品类别成交额占比分析】")
    print("-" * 70)
    print(f"{'商品类别':<12} {'成交额(元)':<15} {'占比':<10}")
    print("-" * 70)
    for _, row in category_sales.iterrows():
        print(f"{row['商品类别']:<12} {row['成交额']:>12,.2f} {row['占比']:>8.2f}%")
    
    print("\n【三、高消费用户分析】")
    print("-" * 70)
    print(f"总用户数: {user_analysis['总用户数']}")
    print(f"高消费用户数 (≥500元): {user_analysis['高消费用户数']}")
    print(f"高消费用户占比: {user_analysis['高消费用户占比']:.2f}%")
    
    print("\n【四、业务意义说明】")
    print("-" * 70)
    print("""
1. 每日成交额与环比增长率分析：
   - 通过环比增长率可以观察业务增长趋势
   - 正增长表示业务扩张，负增长需要关注问题原因
   - 建议关注异常波动日期，分析促销活动或外部因素影响

2. 商品类别成交额占比分析：
   - 识别核心业务品类和增长潜力品类
   - 服装鞋帽和电子产品通常是高价值品类
   - 可据此优化库存配置和营销资源分配

3. 高消费用户分析：
   - 高消费用户是核心客户群体，需要重点维护
   - 建议针对高消费用户设计会员权益和专属优惠
   - 分析高消费用户行为特征，指导精准营销

4. 可视化图表说明：
   - 柱状图+折线图：直观展示成交额变化和增长趋势
   - 饼图：清晰展示各类别占比结构
   - 横向条形图：便于比较各类别成交额大小
   - 用户分布图：了解用户消费层次结构
""")

def main():
    print("正在生成模拟订单数据...")
    df = generate_order_data(n_orders=2000)
    print(f"成功生成 {len(df)} 条订单数据\n")
    
    print("正在进行数据分析...")
    daily_sales = analyze_daily_sales(df)
    category_sales = analyze_category_sales(df)
    user_analysis = analyze_high_value_users(df)
    
    print_analysis_report(daily_sales, category_sales, user_analysis)
    
    print("\n正在生成可视化图表...")
    fig = create_visualizations(daily_sales, category_sales, user_analysis)
    
    output_file = 'order_analysis_result.png'
    fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"图表已保存至: {output_file}")
    
    df.to_csv('order_data.csv', index=False, encoding='utf-8-sig')
    print("原始数据已保存至: order_data.csv")
    
    daily_sales.to_csv('daily_sales.csv', index=False, encoding='utf-8-sig')
    print("每日成交额数据已保存至: daily_sales.csv")
    
    category_sales.to_csv('category_sales.csv', index=False, encoding='utf-8-sig')
    print("类别成交额数据已保存至: category_sales.csv")
    
    plt.show()

if __name__ == '__main__':
    main()
