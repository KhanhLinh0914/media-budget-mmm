import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
    "# 02 Exploratory analysis\n"
    "Goal: see trend, seasonality, channel spend patterns, and which variables move with revenue "
    "before building any model. Data is the simulated Robyn demo set, cleaned in notebook 01."
))

cells.append(nbf.v4.new_code_cell(
    "import pandas as pd, numpy as np\n"
    "import matplotlib.pyplot as plt\n"
    "from pathlib import Path\n"
    "\n"
    "Path('../reports/figures').mkdir(parents=True, exist_ok=True)\n"
    "df = pd.read_csv('../data/processed/mmm_clean.csv', parse_dates=['date'])\n"
    "spend = ['tv_S','ooh_S','print_S','facebook_S','search_S']\n"
    "print(df.shape, df.date.min().date(), df.date.max().date())"
))

cells.append(nbf.v4.new_markdown_cell("## 1. Revenue over time"))
cells.append(nbf.v4.new_code_cell(
    "fig, ax = plt.subplots(figsize=(11, 4))\n"
    "ax.plot(df.date, df.revenue, color='lightgray', label='weekly revenue')\n"
    "ax.plot(df.date, df.revenue.rolling(13, center=True).mean(), color='black', label='13-week average')\n"
    "ax.set_title('Weekly revenue (simulated data)')\n"
    "ax.set_ylabel('revenue')\n"
    "ax.legend()\n"
    "fig.tight_layout()\n"
    "fig.savefig('../reports/figures/01_revenue_over_time.png', dpi=150)\n"
    "plt.show()\n"
    "\n"
    "first_year = df.revenue.iloc[:52].mean()\n"
    "last_year = df.revenue.iloc[-52:].mean()\n"
    "print('average revenue, first 52 weeks:', round(first_year))\n"
    "print('average revenue, last 52 weeks :', round(last_year))\n"
    "print('change:', round((last_year / first_year - 1) * 100, 1), '%')"
))

cells.append(nbf.v4.new_markdown_cell("## 2. Seasonality"))
cells.append(nbf.v4.new_code_cell(
    "df['month'] = df.date.dt.month\n"
    "by_month = df.groupby('month').revenue.mean()\n"
    "fig, ax = plt.subplots(figsize=(8, 3.5))\n"
    "ax.bar(by_month.index, by_month.values, color='gray')\n"
    "ax.set_xticks(range(1, 13))\n"
    "ax.set_title('Average weekly revenue by calendar month')\n"
    "ax.set_xlabel('month')\n"
    "fig.tight_layout()\n"
    "fig.savefig('../reports/figures/02_seasonality_by_month.png', dpi=150)\n"
    "plt.show()\n"
    "print((by_month / by_month.mean()).round(2).to_dict())"
))

cells.append(nbf.v4.new_markdown_cell("## 3. Spend by channel"))
cells.append(nbf.v4.new_code_cell(
    "fig, axes = plt.subplots(len(spend), 1, figsize=(11, 9), sharex=True)\n"
    "for ax, col in zip(axes, spend):\n"
    "    ax.plot(df.date, df[col], color='black', linewidth=1)\n"
    "    ax.set_ylabel(col)\n"
    "axes[0].set_title('Weekly spend by channel')\n"
    "fig.tight_layout()\n"
    "fig.savefig('../reports/figures/03_spend_by_channel.png', dpi=150)\n"
    "plt.show()\n"
    "\n"
    "total = df[spend].sum()\n"
    "print('share of total spend:')\n"
    "print((total / total.sum()).round(3))\n"
    "print('weeks with spend > 0:')\n"
    "print((df[spend] > 0).sum())"
))

cells.append(nbf.v4.new_markdown_cell(
    "## 4. What moves with revenue\n"
    "Correlation only. It does not show cause. Channels that run in bursts and variables "
    "that share a trend can look related for reasons that have nothing to do with advertising."
))
cells.append(nbf.v4.new_code_cell(
    "cols = spend + ['competitor_sales_B', 'newsletter', 'facebook_I', 'search_clicks_P']\n"
    "corr = df[cols + ['revenue']].corr()['revenue'].drop('revenue').sort_values()\n"
    "fig, ax = plt.subplots(figsize=(7, 4))\n"
    "ax.barh(corr.index, corr.values, color='gray')\n"
    "ax.axvline(0, color='black', linewidth=0.8)\n"
    "ax.set_title('Correlation with weekly revenue')\n"
    "fig.tight_layout()\n"
    "fig.savefig('../reports/figures/04_correlation_with_revenue.png', dpi=150)\n"
    "plt.show()\n"
    "print(corr.round(2))"
))

cells.append(nbf.v4.new_markdown_cell("## 5. Spend channels against each other"))
cells.append(nbf.v4.new_code_cell(
    "print(df[spend].corr().round(2))\n"
    "print()\n"
    "print('weeks with the two named events:')\n"
    "print(df.loc[(df.event1 == 1) | (df.event2 == 1), ['date', 'revenue', 'event1', 'event2']])\n"
    "print('median revenue for comparison:', round(df.revenue.median()))"
))

nb["cells"] = cells
nbf.write(nb, "notebooks/02_eda.ipynb")
print("built")
