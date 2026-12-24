# %% [markdown]
# # DSC8305 - Nile Retailers Ltd: analysis code
# Produces every table, figure and statistic used in the Milestone 1-4 document and the Milestone 5 report.
#
# **To run:** keep the folder structure (`data/`, `code/`, `outputs/`) and run all cells from the `code/` folder.
# Packages: pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib, openpyxl.

# %%
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from patsy import build_design_matrices
from scipy import stats, optimize
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.imputation import mice
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
try: display
except NameError: display = print      # lets the .py version run outside Jupyter

ROOT = Path.cwd().parent if Path.cwd().name == "code" else Path.cwd()
FIG = ROOT / "outputs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
SEED = 8305
R, T = {}, {}                      # R = key statistics, T = tables exported to Excel
pd.set_option("display.width", 200, "display.max_columns", 40, "display.float_format", "{:,.4f}".format)

BRANCHES = ["Kampala", "Wakiso", "Mukono", "Jinja"]
BCOL = dict(zip(BRANCHES, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#b9b9b9", "#191919"
plt.rcParams.update({"font.family": ["Trebuchet MS", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .7, "axes.axisbelow": True,
    "axes.edgecolor": "#999999", "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "legend.frameon": False})
mil = FuncFormatter(lambda v, _: f"{v/1e6:,.0f}")
thou = FuncFormatter(lambda v, _: f"{v/1e3:,.0f}")

def save(name):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png"); plt.show()

def barlab(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x()+b.get_width()/2, b.get_height()), ha="center", va="bottom",
                    fontsize=8.5, xytext=(0, 2), textcoords="offset points", zorder=5,
                    bbox=dict(fc="white", ec="none", pad=.6))

X = pd.read_excel(ROOT / "data" / "Nile_Retailers_Project_Exam_Data.xlsx", sheet_name=None)
cust, sales, month = X["Customer_Behaviour"].copy(), X["Sales_Transactions"].copy(), X["Monthly_Branch_Financials"].copy()
fs, inv, ret = X["Branch_Financial_Statements"].copy(), X["Investment_Appraisal"].copy(), X["Monthly_Investment_Returns"].copy()
{k: v.shape for k, v in X.items()}

# %% [markdown]
# ## Milestone 1(e): workflow diagram

# %%
steps = [("1. Understand", "Problems, objectives,\nanalytical questions"), ("2. Prepare", "Audit, reconcile,\nrepair, link on ID"),
         ("3. Explore", "Customers, sales,\nbranch trends"), ("4. Model", "OLS spending model,\nlogistic churn model"),
         ("5. Appraise", "Ratios, budget, NPV,\nIRR, portfolios"), ("6. Interpret", "Test robustness,\nweigh limitations"),
         ("7. Report", "Management report,\nfive recommendations")]
fig, ax = plt.subplots(figsize=(10, 2.1)); ax.axis("off"); ax.set(xlim=(0, 7), ylim=(-.55, 1.1))
for i, (h, b) in enumerate(steps):
    ax.add_patch(plt.Rectangle((i+.05, .1), .86, .85, fc="#e9f2fd", ec=BLUE, lw=1.2))
    ax.text(i+.48, .75, h, ha="center", weight="bold", fontsize=9.5)
    ax.text(i+.48, .38, b, ha="center", va="center", fontsize=7.4)
    if i < 6: ax.annotate("", (i+1.05, .52), (i+.91, .52), arrowprops=dict(arrowstyle="->", color=INK))
ax.annotate("", (1.48, .08), (5.48, .08), arrowprops=dict(arrowstyle="->", color="#777777", ls="--", connectionstyle="arc3,rad=-0.12"))
ax.text(3.48, -.5, "Return to data preparation when checks expose a problem", ha="center", fontsize=8.5, color="#555555")
save("fig01_workflow")

# %% [markdown]
# ## Milestone 2(a): data audit
# Nothing is deleted or overwritten. Derived and repaired values go in new columns.

# %%
aud = []
for n, d, k in [("Customer_Behaviour", cust, ["Customer_ID"]), ("Sales_Transactions", sales, ["Transaction_ID"]), ("Monthly_Branch_Financials", month, ["Branch", "Month"])]:
    aud.append([n, len(d), d.shape[1], " + ".join(k), int(d.duplicated(k).sum()), int(d.drop(columns=k).duplicated().sum()), int(d.isna().sum().sum())])
T["audit"] = pd.DataFrame(aud, columns=["Dataset", "Rows", "Columns", "Key", "Duplicate keys", "Duplicate rows (ignoring key)", "Missing cells"])
miss = pd.concat([d.isna().sum()[lambda x: x > 0].rename("Missing").to_frame().assign(Dataset=n, Rows=len(d))
                  for n, d in [("Customer_Behaviour", cust), ("Sales_Transactions", sales)]])
miss["Percent"] = 100*miss.Missing/miss.Rows
T["missing"] = miss.rename_axis("Variable").reset_index()
display(T["audit"]); display(T["missing"])

# %%
# Accounting identities (largest absolute difference, UGX) and coding rules
gross = sales.Quantity*sales.Unit_Price_UGX
month["Year"] = month.Month.dt.year
ann = month.groupby(["Branch", "Year"], as_index=False)[["Actual_Revenue_UGX", "Actual_Operating_Expenses_UGX", "Operating_Profit_UGX"]].sum().merge(
    fs, left_on=["Branch", "Year"], right_on=["Branch", "Financial_Year"])
dec = month[month.Month.dt.month == 12].merge(fs, left_on=["Branch", "Year"], right_on=["Branch", "Financial_Year"], suffixes=("_m", "_a"))
chk = {
 "Sales: revenue = quantity x price - discount": (gross-sales.Discount_UGX-sales.Sales_Revenue_UGX).abs().max(),
 "Sales: gross profit = revenue - COGS": (sales.Sales_Revenue_UGX-sales.Cost_of_Goods_Sold_UGX-sales.Gross_Profit_UGX).abs().max(),
 "Monthly: operating profit = revenue - COGS - operating expenses": (month.Actual_Revenue_UGX-month.Cost_of_Goods_Sold_UGX-month.Actual_Operating_Expenses_UGX-month.Operating_Profit_UGX).abs().max(),
 "Monthly revenue summed = annual revenue": (ann.Actual_Revenue_UGX-ann.Revenue_UGX).abs().max(),
 "Monthly operating expenses summed = annual operating expenses": (ann.Actual_Operating_Expenses_UGX-ann.Operating_Expenses_UGX).abs().max(),
 "Annual: assets = liabilities + equity": (fs.Total_Assets_UGX-fs.Total_Liabilities_UGX-fs.Equity_UGX).abs().max(),
 "Annual: current assets = sum of components": (fs.Current_Assets_UGX-fs[["Cash_UGX", "Closing_Inventory_UGX", "Accounts_Receivable_UGX", "Other_Current_Assets_UGX"]].sum(axis=1)).abs().max(),
 "December month-end inventory vs annual closing inventory": (dec.Inventory_UGX-dec.Closing_Inventory_UGX).abs().max(),
 "December month-end total assets vs annual total assets": (dec.Total_Assets_UGX_m-dec.Total_Assets_UGX_a).abs().max()}
T["reconciliation"] = pd.DataFrame(chk.items(), columns=["Check", "Largest absolute difference (UGX)"])
display(T["reconciliation"])
R["asset_ratio"] = (dec.Total_Assets_UGX_a/dec.Total_Assets_UGX_m).mean()
R["inventory_gap_pct"] = 100*(dec.Closing_Inventory_UGX/dec.Inventory_UGX-1).mean()
R["noncredit_overdue"] = int(((sales.Payment_Method != "Credit") & ((sales.Days_Past_Due > 0) | (sales.Defaulted > 0))).sum())
R["neg_gp_n"] = int((sales.Gross_Profit_UGX < 0).sum())
R["neg_gp_ugx"] = int(sales.Gross_Profit_UGX[sales.Gross_Profit_UGX < 0].sum())
R["fraud_n"], R["fraud_pct"] = int(sales.Fraud_Flag.sum()), 100*sales.Fraud_Flag.mean()
R["spend_floor_n"] = int((cust.Average_Monthly_Spending_UGX == 30000).sum())
R["tenure_cap_n"] = int((cust.Customer_Tenure_Months == 96).sum())
R["sales_share_of_branch_rev"] = 100*sales.Sales_Revenue_UGX.sum()/month.Actual_Revenue_UGX.sum()

# Unusual values: Tukey 1.5 x IQR rule
out = []
for n, v in [("Age (years)", cust.Age), ("Tenure (months)", cust.Customer_Tenure_Months), ("Visits per month", cust.Visits_Per_Month),
             ("Average monthly spending (UGX)", cust.Average_Monthly_Spending_UGX), ("Quantity (units)", sales.Quantity),
             ("Unit price (UGX)", sales.Unit_Price_UGX), ("Transaction revenue (UGX)", sales.Sales_Revenue_UGX)]:
    a, b = v.quantile([.25, .75]); lo, hi = a-1.5*(b-a), b+1.5*(b-a)
    out.append([n, v.min(), v.median(), v.max(), hi, int(((v < lo) | (v > hi)).sum())])
T["outliers"] = pd.DataFrame(out, columns=["Variable", "Minimum", "Median", "Maximum", "Upper fence", "Outside fences"])
display(T["outliers"])

# %%
# Preparation: repair the discount rate (exactly recoverable), label unknown categories, keep everything else as supplied
implied = sales.Discount_UGX/gross
R["disc_max_err"] = (implied-sales.Discount_Rate).abs().max()
sales["Discount_Rate_Clean"] = sales.Discount_Rate.fillna(implied)
sales["Category_Clean"] = sales.Product_Category.fillna("Not recorded")
cust["Location_Clean"] = cust.Location.fillna("Not recorded")
cust["Customer_Type"] = pd.Categorical(cust.Customer_Type, ["Occasional", "Regular", "Premium"])
cust["Loyalty"] = (cust.Loyalty_Member == "Yes").astype(int)
# Is missingness related to the outcomes?
mt = []
for k in ["Satisfaction_Score", "Complaints"]:
    na = cust[k].isna()
    mt.append([k, int(na.sum()), stats.fisher_exact(pd.crosstab(na, cust.Churned))[1],
               stats.ttest_ind(cust.Average_Monthly_Spending_UGX[na], cust.Average_Monthly_Spending_UGX[~na], equal_var=False)[1]])
T["missingness_tests"] = pd.DataFrame(mt, columns=["Variable", "Missing", "p (churn, Fisher)", "p (spending, Welch)"])
display(T["missingness_tests"])

# %% [markdown]
# ## Milestone 2(b): integration

# %%
linked = sales.merge(cust, on="Customer_ID", how="left", validate="m:1", indicator=True)
agg = sales.groupby("Customer_ID").agg(Transactions=("Transaction_ID", "size"), Revenue_UGX=("Sales_Revenue_UGX", "sum"), Gross_Profit_UGX=("Gross_Profit_UGX", "sum"),
      First=("Transaction_Date", "min"), Last=("Transaction_Date", "max"), Branches=("Branch", "nunique")).reset_index()
cs = cust.merge(agg, on="Customer_ID", how="left", validate="1:1")
cs["Recorded_Monthly_UGX"] = cs.Revenue_UGX/24
start = pd.Timestamp("2025-12-31") - pd.to_timedelta(cs.Customer_Tenure_Months*30.44, unit="D")
r_, p_ = stats.pearsonr(cs.Average_Monthly_Spending_UGX, cs.Revenue_UGX)
L = dict(unmatched=int((linked._merge != "both").sum()), link_rows=len(linked), link_cols=linked.shape[1]-1, link_tx_mean=cs.Transactions.mean(), link_tx_min=int(cs.Transactions.min()),
   link_tx_max=int(cs.Transactions.max()), link_r=r_, link_p=p_, rec_month=cs.Recorded_Monthly_UGX.mean(), stated_month=cs.Average_Monthly_Spending_UGX.mean(),
   pre_tenure=int((cs.First < start).sum()), multi_branch=100*(cs.Branches >= 3).mean(), same_branch=100*(linked.Branch == linked.Location).mean(),
   churn_recent=int(((cs.Churned == 1) & (cs.Last >= "2025-10-01")).sum()), churn_tx=cs.Transactions[cs.Churned == 1].mean(), stay_tx=cs.Transactions[cs.Churned == 0].mean())
R.update(L); L

# %% [markdown]
# ## Milestone 2(c): descriptive summaries

# %%
STAT = ["count", "mean", "std", "min", "median", "max"]
num = cust[["Age", "Customer_Tenure_Months", "Visits_Per_Month", "Average_Monthly_Spending_UGX", "Satisfaction_Score", "Complaints"]]
T["desc_customer"] = num.agg(STAT).T.rename_axis("Variable").reset_index()
T["desc_sales"] = sales[["Quantity", "Unit_Price_UGX", "Discount_Rate_Clean", "Sales_Revenue_UGX", "Gross_Profit_UGX"]].agg(STAT).T.rename_axis("Variable").reset_index()
cust["Complaints_Band"] = cust.Complaints.map({0: "0", 1: "1", 2: "2 or more", 3: "2 or more"})
cust["Satisfaction_Band"] = cust.Satisfaction_Score.map({1: "1-2", 2: "1-2", 3: "3", 4: "4", 5: "5"})
seg = []
for lab, col in [("Loyalty member", "Loyalty_Member"), ("Customer type", "Customer_Type"), ("Satisfaction", "Satisfaction_Band"), ("Complaints", "Complaints_Band"), ("Gender", "Gender"), ("Residence", "Location_Clean")]:
    for g, d in cust.groupby(col, observed=True):
        seg.append([lab, g, len(d), d.Average_Monthly_Spending_UGX.mean(), 100*d.Churned.mean()])
T["segments"] = pd.DataFrame(seg, columns=["Grouping", "Group", "Customers", "Mean monthly spending (UGX)", "Churn rate (%)"])
R["churn_n"], R["churn_rate"] = int(cust.Churned.sum()), 100*cust.Churned.mean()
display(T["desc_customer"]); display(T["desc_sales"]); display(T["segments"])

# %%
fig, ax = plt.subplots(2, 2, figsize=(9, 5.6))
ax[0, 0].hist(cust.Average_Monthly_Spending_UGX, bins=26, color=BLUE, ec="white"); ax[0, 0].xaxis.set_major_formatter(thou)
ax[0, 0].axvline(cust.Average_Monthly_Spending_UGX.median(), color=INK, ls="--", lw=1.2, label="Median"); ax[0, 0].legend(loc="upper right")
ax[0, 0].set(title="(a) Average monthly spending", xlabel="UGX thousand", ylabel="Customers")
v = cust.Visits_Per_Month.value_counts().sort_index(); ax[0, 1].bar(v.index, v, color=BLUE, width=.75)
ax[0, 1].set(title="(b) Visits per month", xlabel="Visits", ylabel="Customers", xticks=range(1, 11))
v = cust.Satisfaction_Score.value_counts().sort_index(); barlab(ax[1, 0], ax[1, 0].bar(v.index, v, color=BLUE, width=.7), lambda h: f"{h:.0f}")
ax[1, 0].set(title="(c) Satisfaction score (780 scored)", xlabel="Score (1 = low, 5 = high)", ylabel="Customers")
ax[1, 1].hist(cust.Customer_Tenure_Months, bins=24, color=BLUE, ec="white"); ax[1, 1].set(title="(d) Customer tenure", xlabel="Months", ylabel="Customers")
save("fig02_customer_profile")

# %%
fig, ax = plt.subplots(1, 4, figsize=(10, 2.9), sharey=True)
for a, g in zip(ax, ["Loyalty member", "Customer type", "Satisfaction", "Complaints"]):
    d = T["segments"].query("Grouping == @g")
    barlab(a, a.bar(d.Group.astype(str), d["Churn rate (%)"], color=BLUE, width=.65), lambda h: f"{h:.1f}%")
    a.axhline(R["churn_rate"], color=INK, ls="--", lw=1, label="Average, all customers (21%)"); a.set_title(g); a.tick_params(axis="x", labelsize=8.5)
ax[0].set_ylabel("Churn rate (%)"); ax[0].set_ylim(0, 72)
fig.legend(*[x[:1] for x in ax[0].get_legend_handles_labels()], loc="lower center", bbox_to_anchor=(.5, -.07))
save("fig03_churn_by_segment")

# %%
def summ(g):
    d = sales.groupby(g, observed=True).agg(Transactions=("Transaction_ID", "size"), Revenue_UGX=("Sales_Revenue_UGX", "sum"), Gross_Profit_UGX=("Gross_Profit_UGX", "sum"),
        Mean_Discount=("Discount_Rate_Clean", "mean"), Loss_Making_Pct=("Gross_Profit_UGX", lambda x: 100*(x < 0).mean())).reset_index()
    d["Revenue share (%)"] = 100*d.Revenue_UGX/d.Revenue_UGX.sum(); d["Gross margin (%)"] = 100*d.Gross_Profit_UGX/d.Revenue_UGX
    return d
sales["Discount_Band"] = pd.cut(sales.Discount_Rate_Clean, [0, .05, .10, .15, .20, .2501], labels=["0-5%", "5-10%", "10-15%", "15-20%", "20-25%"])
T["sales_category"] = summ("Category_Clean").sort_values("Revenue_UGX", ascending=False)
T["sales_branch"], T["sales_discount"], T["sales_payment"] = summ("Branch"), summ("Discount_Band"), summ("Payment_Method")
for k in ["sales_category", "sales_branch", "sales_discount", "sales_payment"]: display(T[k])

hi = sales.Discount_Rate_Clean > .15
low = sales[sales.Category_Clean.isin(["Groceries", "Electronics"]) & hi]
rho, prho = stats.spearmanr(sales.Discount_Rate_Clean, sales.Quantity)
cr = sales[sales.Payment_Method == "Credit"]
rev_tot, gp_tot = sales.Sales_Revenue_UGX.sum(), sales.Gross_Profit_UGX.sum()
T["credit_branch"] = cr.groupby("Branch").agg(Credit_sales=("Defaulted", "size"), Defaults=("Defaulted", "sum"), Default_rate=("Defaulted", "mean")).reset_index()
S2 = dict(tx_rev=int(rev_tot), gp_total=int(gp_tot), tx_gm=100*gp_tot/rev_tot, disc_total=int(sales.Discount_UGX.sum()), disc_share=100*sales.Discount_UGX.sum()/gross.sum(),
   disc_hi_rev=100*sales.Sales_Revenue_UGX[hi].sum()/rev_tot, disc_hi_gp=100*sales.Gross_Profit_UGX[hi].sum()/gp_tot,
   disc_cap_gain=int((gross*(sales.Discount_Rate_Clean-.15).clip(lower=0)).sum()), disc_qty_rho=rho, disc_qty_p=prho,
   lowmargin_hi_gm={k: 100*d.Gross_Profit_UGX.sum()/d.Sales_Revenue_UGX.sum() for k, d in low.groupby("Category_Clean")},
   credit_n=len(cr), credit_share=100*cr.Sales_Revenue_UGX.sum()/rev_tot, default_n=int(cr.Defaulted.sum()), default_rate=100*cr.Defaulted.mean(),
   default_ugx=int(cr.Sales_Revenue_UGX[cr.Defaulted == 1].sum()), late_rate=100*(cr.Days_Past_Due > 0).mean(), default_p=stats.chi2_contingency(pd.crosstab(cr.Branch, cr.Defaulted))[1],
   tx_rev_year={int(k): int(v) for k, v in sales.groupby(sales.Transaction_Date.dt.year).Sales_Revenue_UGX.sum().items()})
R.update(S2); display(T["credit_branch"]); S2

# %%
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2)); d = T["sales_category"].query("Category_Clean != 'Not recorded'").iloc[::-1]
for a, c, t in [(ax[0], "Revenue share (%)", "(a) Share of revenue"), (ax[1], "Gross margin (%)", "(b) Gross margin")]:
    a.barh(d.Category_Clean, d[c], color=BLUE, height=.65); a.set(title=t, xlabel="Per cent", xlim=(0, d[c].max()*1.17)); a.grid(axis="y", visible=False)
    for i, x in enumerate(d[c]): a.text(x+.6, i, f"{x:.0f}%", va="center", fontsize=8.5)
ax[1].set_yticklabels([]); d = T["sales_discount"]
barlab(ax[2], ax[2].bar(d.Discount_Band.astype(str), d["Gross margin (%)"], color=ORANGE, width=.65), lambda h: f"{h:.0f}%")
ax[2].set(title="(c) Gross margin by discount", ylim=(0, 31), xlabel="Discount rate", ylabel="Per cent"); ax[2].tick_params(axis="x", labelsize=8)
save("fig04_sales_margin")

# %% [markdown]
# ## Milestone 2(d): relationships

# %%
def corr(a, b):
    d = cust[[a, b]].dropna(); r, p = stats.pearsonr(d[a], d[b]); rho, pr = stats.spearmanr(d[a], d[b]); z, se = np.arctanh(r), 1/np.sqrt(len(d)-3)
    return [len(d), r, np.tanh(z-1.96*se), np.tanh(z+1.96*se), p, rho, pr, 100*r*r]
pairs = [("Visits_Per_Month", "Average_Monthly_Spending_UGX", "Visits and spending"), ("Visits_Per_Month", "Satisfaction_Score", "Visits and satisfaction"),
         ("Satisfaction_Score", "Average_Monthly_Spending_UGX", "Satisfaction and spending")]
T["correlations"] = pd.DataFrame([[n]+corr(a, b) for a, b, n in pairs], columns=["Pair", "n", "Pearson r", "CI low", "CI high", "p (Pearson)", "Spearman rho", "p (Spearman)", "r2 (%)"])
display(T["correlations"])
rng = np.random.default_rng(SEED); fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
for a, (x, y, n), (_, row) in zip(ax, pairs, T["correlations"].iterrows()):
    d = cust[[x, y]].dropna(); jx = rng.uniform(-.22, .22, len(d)); jy = rng.uniform(-.22, .22, len(d)) if y == "Satisfaction_Score" else 0   # jitter for display only
    a.scatter(d[x]+jx, d[y]+jy, s=9, alpha=.35, color=BLUE, lw=0)
    b = np.polyfit(d[x], d[y], 1); xs = np.array([d[x].min(), d[x].max()]); a.plot(xs, np.polyval(b, xs), color=ORANGE, lw=2)
    a.set_title(f"{n}\nr = {row['Pearson r']:.2f}, rho = {row['Spearman rho']:.2f}"); a.set_xlabel("Visits per month" if x.startswith("V") else "Satisfaction score (1-5)")
    if y.startswith("Av"): a.yaxis.set_major_formatter(thou); a.set_ylabel("Monthly spending (UGX thousand)")
    else: a.set_ylabel("Satisfaction score (1-5)")
save("fig05_relationships")

# %% [markdown]
# ## Milestone 2(e): branch revenue and operating expenses

# %%
rows = []
for b in BRANCHES:
    d = month[month.Branch == b].sort_values("Month"); y = d.groupby("Year")[["Actual_Revenue_UGX", "Actual_Operating_Expenses_UGX"]].sum(); t = np.arange(24)
    rv, ox = d.Actual_Revenue_UGX, d.Actual_Operating_Expenses_UGX; lr, lo = stats.linregress(t, rv), stats.linregress(t, ox)
    rows.append([b, rv.mean(), 100*rv.std()/rv.mean(), 100*(y.iloc[1, 0]/y.iloc[0, 0]-1), lr.slope, lr.pvalue, ox.mean(), 100*ox.std()/ox.mean(), 100*(y.iloc[1, 1]/y.iloc[0, 1]-1), lo.pvalue,
      100*ox.sum()/rv.sum(), 100*d.Operating_Profit_UGX.sum()/rv.sum()])
T["branch_monthly"] = pd.DataFrame(rows, columns=["Branch", "Mean revenue", "Revenue CV %", "Revenue growth %", "Revenue slope/month", "Revenue slope p", "Mean opex", "Opex CV %",
    "Opex growth %", "Opex slope p", "Opex/revenue %", "Operating margin %"])
display(T["branch_monthly"])
sea = month.groupby(month.Month.dt.month).Actual_Revenue_UGX.sum(); R["seasonal_index"] = {int(k): float(v) for k, v in (100*sea/sea.mean()).round(1).items()}
print(R["seasonal_index"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
for a, c, t in [(ax[0], "Actual_Revenue_UGX", "(a) Monthly revenue"), (ax[1], "Actual_Operating_Expenses_UGX", "(b) Monthly operating expenses")]:
    for b in BRANCHES:
        d = month[month.Branch == b].sort_values("Month"); a.plot(d.Month, d[c], color=BCOL[b], lw=2, label=b)
    a.yaxis.set_major_formatter(mil); a.set(title=t, ylabel="UGX million"); a.set_ylim(0); a.tick_params(axis="x", labelsize=8)
fig.legend(*ax[0].get_legend_handles_labels(), ncol=4, loc="lower center", bbox_to_anchor=(.5, -.06))
save("fig06_branch_trends")

# %% [markdown]
# ## Milestone 3(a) and (b): spending model (OLS)

# %%
XV = "Age + Customer_Tenure_Months + Visits_Per_Month + Satisfaction_Score + Complaints + Loyalty + C(Customer_Type)"
SP = "Average_Monthly_Spending_UGX ~ " + XV
REG, PRE = "C(Customer_Type)[T.Regular]", "C(Customer_Type)[T.Premium]"
NAMES = {"Intercept": "Constant", REG: "Type: Regular (vs Occasional)", PRE: "Type: Premium (vs Occasional)", "Age": "Age (years)", "Customer_Tenure_Months": "Tenure (months)",
         "Visits_Per_Month": "Visits per month", "Satisfaction_Score": "Satisfaction score", "Complaints": "Complaints", "Loyalty": "Loyalty member (vs non-member)"}
ORDER = ["Intercept", "Age", "Customer_Tenure_Months", "Visits_Per_Month", "Satisfaction_Score", "Complaints", "Loyalty", REG, PRE]
cc = cust.dropna(subset=["Satisfaction_Score", "Complaints"]).reset_index(drop=True)
ols = smf.ols(SP, cc).fit(); y = cc.Average_Monthly_Spending_UGX
hc = pd.Series(ols.get_robustcov_results("HC3").pvalues, ols.params.index); sdx = pd.Series(ols.model.exog.std(0, ddof=1), ols.params.index); ci = ols.conf_int()
vif = pd.Series([np.nan]+[variance_inflation_factor(ols.model.exog, i) for i in range(1, len(ols.params))], ols.params.index)
T["ols"] = pd.DataFrame({"Variable": pd.Series(NAMES), "Coefficient": ols.params, "Std. error": ols.bse, "t": ols.tvalues, "p": ols.pvalues, "CI low": ci[0], "CI high": ci[1],
     "Std. beta": ols.params*sdx/y.std(), "p (HC3)": hc, "VIF": vif}).loc[ORDER].reset_index(drop=True)
display(T["ols"])

# %%
# Adequacy: specification, residual, influence, collinearity and out-of-sample checks
infl = ols.get_influence(); cook = infl.cooks_distance[0]
fold = np.random.default_rng(SEED).permutation(len(cc)) % 10; pr = np.empty(len(cc))
for k in range(10): pr[fold == k] = smf.ols(SP, cc[fold != k]).fit().predict(cc[fold == k])
trimmed = smf.ols(SP, cc[cook < 4/len(cc)]).fit()
O = dict(ols_n=int(ols.nobs), ols_r2=ols.rsquared, ols_adj=ols.rsquared_adj, ols_F=ols.fvalue, ols_Fp=ols.f_pvalue, ols_rmse=np.sqrt(ols.mse_resid), mean_spend=y.mean(),
   bp_p=sm.stats.het_breuschpagan(ols.resid, ols.model.exog)[1], jb_p=stats.jarque_bera(ols.resid)[1], reset_p=float(sm.stats.linear_reset(ols, power=2, use_f=True).pvalue),
   cook_max=cook.max(), cook_n=int((cook > 4/len(cc)).sum()), vif_max=vif.max(), cv_r2=1-((y-pr)**2).sum()/((y-y.mean())**2).sum(), cv_rmse=np.sqrt(((y-pr)**2).mean()),
   log_r2=smf.ols(SP.replace("Average_Monthly_Spending_UGX", "np.log(Average_Monthly_Spending_UGX)"), cc).fit().rsquared, trim_p=trimmed.pvalues.to_dict(),
   type_F_p=float(ols.f_test(f"{REG} = 0, {PRE} = 0").pvalue))
R.update(O); O

# %%
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2)); sr = infl.resid_studentized_internal
ax[0].scatter(ols.fittedvalues, ols.resid, s=9, alpha=.4, color=BLUE, lw=0); ax[0].axhline(0, color=INK, lw=1)
lw = sm.nonparametric.lowess(ols.resid, ols.fittedvalues); ax[0].plot(lw[:, 0], lw[:, 1], color=ORANGE, lw=2)
ax[0].xaxis.set_major_formatter(thou); ax[0].yaxis.set_major_formatter(thou); ax[0].set(title="(a) Residuals and fitted values", xlabel="Fitted (UGX thousand)", ylabel="Residual (UGX thousand)")
(q, o), _ = stats.probplot(sr); ax[1].scatter(q, o, s=9, alpha=.5, color=BLUE, lw=0); ax[1].plot(q, q, color=ORANGE, lw=2); ax[1].set(title="(b) Normal Q-Q", xlabel="Theoretical quantile", ylabel="Standardised residual")
ax[2].vlines(range(len(cook)), 0, cook, color=BLUE, lw=.8); ax[2].axhline(4/len(cc), color=ORANGE, ls="--", lw=1.5, label="4/n guide"); ax[2].legend(); ax[2].set(title="(c) Cook's distance", xlabel="Observation", ylabel="Distance")
save("fig07_ols_diagnostics")

# %% [markdown]
# ## Milestone 3(c): churn model (logistic regression)

# %%
CH = "Churned ~ " + XV
logit = smf.logit(CH, cc).fit(disp=0); lci = logit.conf_int(); ame = logit.get_margeff().summary_frame()
T["logit"] = pd.DataFrame({"Variable": pd.Series(NAMES), "Coefficient": logit.params, "Std. error": logit.bse, "z": logit.tvalues, "p": logit.pvalues, "Odds ratio": np.exp(logit.params),
    "OR low": np.exp(lci[0]), "OR high": np.exp(lci[1]), "AME (pp)": 100*ame["dy/dx"]}).loc[ORDER].reset_index(drop=True)
display(T["logit"])
p = pd.Series(np.asarray(logit.predict())); yb = cc.Churned; g = pd.qcut(p, 10, labels=False)
o, e, n = yb.groupby(g).sum(), p.groupby(g).sum(), yb.groupby(g).size(); hl = (((o-e)**2)/(e*(1-e/n))).sum()
T["calibration"] = pd.DataFrame({"Risk decile": range(1, 11), "Customers": n, "Observed churn": o, "Expected churn": e})
cvp = np.empty(len(cc))
for tr, te in StratifiedKFold(10, shuffle=True, random_state=SEED).split(cc, yb): cvp[te] = smf.logit(CH, cc.iloc[tr]).fit(disp=0).predict(cc.iloc[te])
noT = smf.logit(CH.replace(" + C(Customer_Type)", ""), cc).fit(disp=0)
top, flag = cvp >= np.quantile(cvp, .8), cvp >= .30
G = dict(lg_n=int(logit.nobs), lg_events=int(yb.sum()), lg_r2=logit.prsquared, lg_llr=logit.llr, lg_p=logit.llr_pvalue, hl=hl, hl_p=1-stats.chi2.cdf(hl, 8), auc=roc_auc_score(yb, p), auc_cv=roc_auc_score(yb, cvp),
   type_lr_p=stats.chi2.sf(2*(logit.llf-noT.llf), 2), top20_capture=100*yb[top].sum()/yb.sum(), top20_rate=100*yb[top].mean(), bottom20_rate=100*yb[cvp <= np.quantile(cvp, .2)].mean(),
   flag30_n=int(flag.sum()), flag30_sens=100*yb[flag].sum()/yb.sum(), flag30_prec=100*yb[flag].mean(),
   linearity_p={v: smf.logit(f"{CH} + I({v}**2)", cc).fit(disp=0).pvalues.iloc[-1] for v in ["Age", "Customer_Tenure_Months", "Visits_Per_Month", "Satisfaction_Score"]})
R.update(G); G

# %%
# Robustness: multiple imputation by chained equations (all 800 customers, 20 imputations, Rubin's rules)
np.random.seed(SEED)
mi = cust[["Average_Monthly_Spending_UGX", "Churned", "Age", "Customer_Tenure_Months", "Visits_Per_Month", "Satisfaction_Score", "Complaints", "Loyalty"]].astype(float).copy()
mi["Regular"], mi["Premium"] = (cust.Customer_Type == "Regular").astype(float), (cust.Customer_Type == "Premium").astype(float)
def pool(formula, model, M=20):
    imp = mice.MICEData(mi); b, v = [], []
    for _ in range(M):
        imp.update_all(5); f = model(formula, imp.data).fit(**({"disp": 0} if model is smf.logit else {})); b.append(f.params); v.append(f.bse**2)
    b, v = pd.DataFrame(b), pd.DataFrame(v); q = b.mean(); within, between = v.mean(), b.var(); total = within+(1+1/M)*between; df = (M-1)*(1+within/((1+1/M)*between))**2
    return q, 2*stats.t.sf(abs(q/np.sqrt(total)), df)
rhs = "Age + Customer_Tenure_Months + Visits_Per_Month + Satisfaction_Score + Complaints + Loyalty + Regular + Premium"
(qo, po), (ql, pl) = pool("Average_Monthly_Spending_UGX ~ "+rhs, smf.ols), pool("Churned ~ "+rhs, smf.logit)
T["mi_sensitivity"] = pd.DataFrame({"Variable": [NAMES[k] for k in ORDER[1:]], "OLS complete case": ols.params[ORDER[1:]].values, "OLS imputed": qo.values[1:], "OLS imputed p": np.asarray(po)[1:],
     "OR complete case": np.exp(logit.params[ORDER[1:]]).values, "OR imputed": np.exp(ql).values[1:], "Logit imputed p": np.asarray(pl)[1:]})
display(T["mi_sensitivity"])

# %%
d = T["logit"].iloc[1:].iloc[::-1]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.7, 1]}); NS = "#8a8a8a"
for i, (_, r) in enumerate(d.iterrows()):
    s = r.p < .05; c = BLUE if s else NS
    ax[0].plot([r["OR low"], r["OR high"]], [i, i], color=c, lw=2); ax[0].plot(r["Odds ratio"], i, "o" if s else "D", color=c, ms=8, mfc=c if s else "white")
    ax[0].text(2.42, i, f"{r['Odds ratio']:.2f}", va="center", fontsize=9)
ax[0].set_xscale("log"); ax[0].set_xlim(.22, 2.9); ax[0].minorticks_off(); ax[0].set_xticks([.25, .5, 1, 2], ["0.25", "0.5", "1", "2"]); ax[0].axvline(1, color=INK, lw=1); ax[0].set_yticks(range(8), d.Variable)
ax[0].set(title="(a) Odds ratios for churn, 95% CI", xlabel="Odds ratio, log scale (below 1 = lower churn odds)")
ax[0].plot([], [], "o-", color=BLUE, label="p < 0.05"); ax[0].plot([], [], "D-", color=NS, mfc="white", label="Not significant"); ax[0].legend(loc="upper center", bbox_to_anchor=(.45, -.2), ncol=2, fontsize=8.5)
fpr, tpr, _ = roc_curve(yb, cvp); ax[1].plot(fpr, tpr, color=BLUE, lw=2); ax[1].plot([0, 1], [0, 1], color=GREY, ls="--"); ax[1].text(.45, .2, f"Cross-validated\nAUC = {R['auc_cv']:.2f}")
ax[1].set(title="(b) ROC curve", xlabel="False positive rate", ylabel="True positive rate")
save("fig08_churn_model")

# %% [markdown]
# ## Milestone 3(d): predicted churn for customers A, B and C

# %%
abc = pd.DataFrame({"Customer": ["A", "B", "C"], "Age": [25, 40, 55], "Customer_Tenure_Months": [6, 36, 12], "Visits_Per_Month": [2, 5, 2], "Satisfaction_Score": [2, 4, 2], "Complaints": [2, 0, 3],
                    "Loyalty": [0, 1, 0], "Customer_Type": pd.Categorical(["Occasional", "Premium", "Regular"], ["Occasional", "Regular", "Premium"])})
b = logit.params                       # written out so the calculation can be followed by hand
lp = (b["Intercept"] + b["Age"]*abc.Age + b["Customer_Tenure_Months"]*abc.Customer_Tenure_Months + b["Visits_Per_Month"]*abc.Visits_Per_Month + b["Satisfaction_Score"]*abc.Satisfaction_Score
      + b["Complaints"]*abc.Complaints + b["Loyalty"]*abc.Loyalty + b[REG]*(abc.Customer_Type == "Regular") + b[PRE]*(abc.Customer_Type == "Premium")).astype(float)
expit = lambda z: 1/(1+np.exp(-z))
Xn = np.asarray(build_design_matrices([logit.model.data.design_info], abc)[0]) if hasattr(logit.model.data, "design_info") else None
if Xn is None:                         # same matrix built directly, in the model's coefficient order
    cols = {"Intercept": 1.0, REG: (abc.Customer_Type == "Regular").astype(float), PRE: (abc.Customer_Type == "Premium").astype(float)}
    Xn = np.column_stack([np.broadcast_to(cols[k] if k in cols else abc[k].astype(float), 3) for k in b.index])
se = np.sqrt(np.einsum("ij,jk,ik->i", Xn, logit.cov_params().values, Xn))
abc["Linear predictor"], abc["Predicted probability"], abc["CI low"], abc["CI high"] = lp, expit(lp), expit(lp-1.96*se), expit(lp+1.96*se)
abc["Rank"] = abc["Predicted probability"].rank(ascending=False).astype(int)
assert np.allclose(abc["Predicted probability"], logit.predict(abc))      # hand calculation agrees with the software
T["abc"] = abc.assign(Customer_Type=abc.Customer_Type.astype(str)); display(T["abc"])

# Score the customers who have not churned, for a retention watch-list
act = cust[cust.Churned == 0].copy(); act["Churn_Probability"] = logit.predict(act); act["Monthly_Spending_at_Risk_UGX"] = act.Churn_Probability*act.Average_Monthly_Spending_UGX
w = act[act.Churn_Probability >= .30].sort_values("Monthly_Spending_at_Risk_UGX", ascending=False)
K = dict(active_n=len(act), active_scored=int(act.Churn_Probability.notna().sum()), active_hi=len(w), active_hi_spend=w.Average_Monthly_Spending_UGX.mean(), active_hi_nonmember=100*(w.Loyalty == 0).mean(),
         churned_spend=int(cust.Average_Monthly_Spending_UGX[cust.Churned == 1].sum()), churned_spend_pct=100*cust.Average_Monthly_Spending_UGX[cust.Churned == 1].sum()/cust.Average_Monthly_Spending_UGX.sum())
R.update(K)
T["retention_watchlist"] = w[["Customer_ID", "Customer_Type", "Loyalty_Member", "Customer_Tenure_Months", "Visits_Per_Month", "Satisfaction_Score", "Complaints", "Average_Monthly_Spending_UGX", "Churn_Probability",
    "Monthly_Spending_at_Risk_UGX"]].assign(Customer_Type=w.Customer_Type.astype(str))
fig, ax = plt.subplots(figsize=(6.5, 2.3)); d = abc.sort_values("Predicted probability"); P = 100*d["Predicted probability"]
ax.barh("Customer "+d.Customer, P, color=BLUE, height=.55, xerr=[P-100*d["CI low"], 100*d["CI high"]-P], ecolor=INK, capsize=4); ax.axvline(R["churn_rate"], color=ORANGE, ls="--", lw=1.6)
ax.text(R["churn_rate"]+1, -.35, "Average churn 21%", fontsize=8.5); ax.set(xlabel="Predicted probability of churn (%), with 95% CI", xlim=(0, 105)); ax.grid(axis="y", visible=False)
for i, v in enumerate(P): ax.text(1.2 if v > 10 else 100*d["CI high"].iloc[i]+1.2, i, f"{v:.1f}%", va="center", color="white" if v > 10 else INK, weight="bold", fontsize=9)
save("fig09_churn_predictions"); K

# %% [markdown]
# ## Milestone 4(a): financial ratios

# %%
r = fs[["Branch", "Financial_Year"]].copy()
r["Current ratio"] = fs.Current_Assets_UGX/fs.Current_Liabilities_UGX
r["Gross margin %"] = 100*fs.Gross_Profit_UGX/fs.Revenue_UGX
r["Net margin %"] = 100*fs.Net_Profit_UGX/fs.Revenue_UGX
r["Inventory turnover"] = fs.Cost_of_Goods_Sold_UGX/((fs.Opening_Inventory_UGX+fs.Closing_Inventory_UGX)/2)
r["Debt-to-equity"] = (fs.Short_Term_Debt_UGX+fs.Long_Term_Debt_UGX)/fs.Equity_UGX            # interest-bearing debt only
r["Total liabilities-to-equity"] = fs.Total_Liabilities_UGX/fs.Equity_UGX                      # wider definition, shown for comparison
r["Days inventory"] = 365/r["Inventory turnover"]
r["Quick ratio"] = (fs.Current_Assets_UGX-fs.Closing_Inventory_UGX)/fs.Current_Liabilities_UGX
r["Interest cover"] = fs.EBIT_UGX/fs.Interest_Expense_UGX
r["Opex/revenue %"] = 100*fs.Operating_Expenses_UGX/fs.Revenue_UGX
r["Revenue (UGX)"], r["Net profit (UGX)"], r["Cash (UGX)"] = fs.Revenue_UGX, fs.Net_Profit_UGX, fs.Cash_UGX
T["ratios"] = r; w = r.pivot(index="Branch", columns="Financial_Year").loc[BRANCHES]
T["ratio_change"] = pd.DataFrame({c: w[c][2025]-w[c][2024] for c in r.columns[2:]}).reset_index(); display(r); display(T["ratio_change"])
R["np_growth"] = {b: 100*(w["Net profit (UGX)"][2025][b]/w["Net profit (UGX)"][2024][b]-1) for b in BRANCHES}
R["totals"] = {c: {int(k): int(v) for k, v in fs.groupby("Financial_Year")[c].sum().items()} for c in ["Revenue_UGX", "Net_Profit_UGX", "Cash_UGX", "Operating_Expenses_UGX"]}
fig, ax = plt.subplots(1, 4, figsize=(10, 2.9))
for a, c, t, dp in zip(ax, ["Current ratio", "Net margin %", "Inventory turnover", "Debt-to-equity"], ["Current ratio", "Net margin (%)", "Inventory turnover (x)", "Debt-to-equity"], [2, 1, 1, 2]):
    for k, (yr, col) in enumerate([(2024, "#a9cdf5"), (2025, BLUE)]):
        for q_ in a.bar(np.arange(4)+(k-.5)*.42, w[c][yr], .39, color=col, label=str(yr)):
            a.annotate(f"{q_.get_height():.{dp}f}", (q_.get_x()+q_.get_width()/2, q_.get_height()), ha="center", va="bottom", fontsize=6.6)
    a.set_xticks(range(4), BRANCHES, fontsize=8, rotation=25); a.set_title(t)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.07)); save("fig10_ratios")

# %% [markdown]
# ## Milestone 4(b): budget performance
# Variance = actual - budget. Revenue above budget is favourable; operating expenses above budget are unfavourable.

# %%
m = month.copy(); m["RevVar"], m["OpVar"] = m.Actual_Revenue_UGX-m.Budgeted_Revenue_UGX, m.Actual_Operating_Expenses_UGX-m.Budgeted_Operating_Expenses_UGX
m["RevPct"], m["OpPct"] = 100*m.RevVar/m.Budgeted_Revenue_UGX, 100*m.OpVar/m.Budgeted_Operating_Expenses_UGX
def bud(d):
    br, bo = d.Budgeted_Revenue_UGX.sum(), d.Budgeted_Operating_Expenses_UGX.sum()
    return {"Budget revenue": br, "Actual revenue": d.Actual_Revenue_UGX.sum(), "Revenue variance": d.RevVar.sum(), "Revenue variance %": 100*d.RevVar.sum()/br,
        "Budget opex": bo, "Actual opex": d.Actual_Operating_Expenses_UGX.sum(), "Opex variance": d.OpVar.sum(), "Opex variance %": 100*d.OpVar.sum()/bo,
        "Months revenue below": int((d.RevVar < 0).sum()), "Months opex above": int((d.OpVar > 0).sum()), "Months both adverse": int(((d.RevVar < 0) & (d.OpVar > 0)).sum())}
T["budget"] = pd.DataFrame([{"Branch": b, **bud(m[m.Branch == b])} for b in BRANCHES]+[{"Branch": "All branches", **bud(m)}])
T["budget_year"] = pd.DataFrame([{"Branch": b, "Year": yr, **bud(m[(m.Branch == b) & (m.Year == yr)])} for b in BRANCHES for yr in (2024, 2025)])
T["budget_tests"] = pd.DataFrame([[b, stats.ttest_1samp(m.RevPct[m.Branch == b], 0)[1], stats.ttest_1samp(m.OpPct[m.Branch == b], 0)[1]] for b in BRANCHES], columns=["Branch", "p revenue", "p opex"])
vcols = ["Branch", "Month", "RevVar", "RevPct", "OpVar", "OpPct"]; T["budget_monthly"] = m[vcols]
T["budget_flags"] = m[((m.RevPct <= -5) & (m.OpPct >= 5)) | (m.RevPct <= -7) | (m.OpPct >= 9)][vcols]
tot = m.groupby("Month")[["RevVar", "OpVar", "Budgeted_Revenue_UGX", "Budgeted_Operating_Expenses_UGX"]].sum()
tot["RevPct"], tot["OpPct"] = 100*tot.RevVar/tot.Budgeted_Revenue_UGX, 100*tot.OpVar/tot.Budgeted_Operating_Expenses_UGX; T["budget_company_month"] = tot.reset_index()
for k in ["budget", "budget_year", "budget_tests", "budget_flags", "budget_company_month"]: display(T[k])

# %%
div = LinearSegmentedColormap.from_list("d", ["#c9501a", "#f2f2f2", "#1f66b8"]); fig, ax = plt.subplots(2, 1, figsize=(10, 4.3), sharex=True)
for a, c, t, sg in [(ax[0], "RevPct", "(a) Revenue variance (% of budget)", 1), (ax[1], "OpPct", "(b) Operating expense variance (% of budget)", -1)]:
    z = m.pivot(index="Branch", columns="Month", values=c).loc[BRANCHES]; im = a.imshow(sg*z, cmap=div, vmin=-10, vmax=10, aspect="auto"); a.grid(False); a.set_yticks(range(4), BRANCHES); a.set_title(t)
    for i in range(4):
        for j in range(24):
            v = z.iloc[i, j]; a.text(j, i, "0" if abs(v) < .5 else f"{v:+.0f}", ha="center", va="center", fontsize=7.6, color="white" if abs(v) > 6 else INK)
    a.set_xticks(range(24), [x.strftime("%b\n%Y") if x.month == 1 else x.strftime("%b") for x in z.columns], fontsize=7.6)
cb = fig.colorbar(im, ax=ax, fraction=.02, pad=.015, ticks=[-9, 0, 9]); cb.ax.set_yticklabels(["Unfavourable", "On budget", "Favourable"], fontsize=8); cb.outline.set_visible(False)
plt.savefig(FIG/"fig11_budget_variance.png"); plt.show()

# %% [markdown]
# ## Milestone 4(c): project appraisal
# Each project is discounted at its own rate. NPV and IRR include the Year 5 terminal value. Payback uses operating cash flows and assumes they arrive evenly within a year.

# %%
CF = [f"Year_{i}_Net_Cash_Flow_UGX" for i in range(1, 6)]
npv = lambda rate, cf: sum(c/(1+rate)**t for t, c in enumerate(cf))
irr = lambda cf: optimize.brentq(lambda q: npv(q, cf), -.9, 2)
def payback(cf):
    c = 0
    for t, x in enumerate(cf):
        if c < 0 <= c+x: return t-1+(-c)/x
        c += x
    return np.nan
rows, sens, flows = [], [], {}
for _, q in inv.iterrows():
    I, k, tv = float(q.Initial_Investment_UGX), q.Discount_Rate, float(q.Terminal_Value_Year_5_UGX)
    op = [-I]+[float(q[c]) for c in CF]; full = op[:-1]+[op[-1]+tv]; flows[q.Project_Name] = (op, full, k); n = npv(k, full)
    rows.append([q.Project_Name, I, 100*k, n, 100*irr(full), payback(op), payback([c/(1+k)**t for t, c in enumerate(full)]), 1+n/I, npv(k, op), 100*irr(op)])
    adj = lambda f: [op[0]]+[c*f for c in op[1:-1]]+[op[-1]*f+tv]
    sens.append([q.Project_Name, n, npv(k, adj(.9)), npv(k, adj(.8)), npv(k+.02, full), npv(k+.04, full), npv(k, op), 100*n/npv(k, [0]+op[1:]), npv(.14, full), npv(.16, full)])
T["appraisal"] = pd.DataFrame(rows, columns=["Project", "Investment", "Rate %", "NPV", "IRR %", "Payback (yrs)", "Discounted payback (yrs)", "Profitability index", "NPV excl. TV", "IRR excl. TV %"])
T["appraisal_sensitivity"] = pd.DataFrame(sens, columns=["Project", "Base NPV", "Cash flows -10%", "Cash flows -20%", "Rate +2 pts", "Rate +4 pts", "No terminal value", "Break-even fall in cash flows %", "NPV at 14%", "NPV at 16%"])
R["incremental_irr"] = 100*irr([a-b for a, b in zip(flows["Warehouse Automation"][1], flows["E-commerce Platform"][1])])
display(T["appraisal"]); display(T["appraisal_sensitivity"]); print("Incremental IRR, warehouse over e-commerce (%):", R["incremental_irr"])
# Funding capacity: what the two NPV-positive projects would do to group leverage if financed wholly by debt
y25 = fs[fs.Financial_Year == 2025]; debt, eq_ = (y25.Short_Term_Debt_UGX+y25.Long_Term_Debt_UGX).sum(), y25.Equity_UGX.sum()
R["funding"] = dict(debt=int(debt), equity=int(eq_), de_now=debt/eq_, de_ecommerce=(debt+360e6)/eq_, de_both=(debt+880e6)/eq_, cash=int(y25.Cash_UGX.sum()), net_profit=int(y25.Net_Profit_UGX.sum()))
print(R["funding"])
PC = dict(zip(flows, ["#257de0", "#f47230", "#00b894"])); fig, ax = plt.subplots(1, 2, figsize=(10, 3.5)); rr = np.linspace(0, .32, 60)
for n, (op, full, k) in flows.items():
    ax[0].plot(range(6), np.cumsum(op), "o-", color=PC[n], lw=2, ms=6, label=n)
    ax[1].plot(100*rr, [npv(q, full) for q in rr], color=PC[n], lw=2); ax[1].plot(100*k, npv(k, full), "o", color=PC[n], ms=9, mec="white")
for a in ax: a.axhline(0, color=INK, lw=1); a.yaxis.set_major_formatter(mil)
ax[0].set(title="(a) Cumulative operating cash flow", xlabel="Year", ylabel="UGX million"); ax[1].set(title="(b) NPV profile (dot = project's own rate)", xlabel="Discount rate (%)", ylabel="NPV (UGX million)")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.07)); save("fig12_appraisal")

# %% [markdown]
# ## Milestone 4(d): returns, risk and portfolios
# Weights were fixed on a stated rationale, not optimised on these data. Sharpe ratio = mean of (return - that month's risk-free rate) / the standard deviation of that difference.

# %%
A = {"Equity_Fund_Return": "Equity", "Government_Bond_Fund_Return": "Government bond", "Treasury_Bill_Fund_Return": "Treasury bill", "Real_Estate_Fund_Return": "Real estate"}
rt = ret.set_index("Month").rename(columns=A); rf = rt.pop("Risk_Free_Rate")
def perf(x):
    e = x-rf; g = (1+x).cumprod(); s = e.mean()/e.std()
    return [100*x.mean(), 100*x.std(), 100*x.min(), 100*x.max(), s, s*12**.5, 100*(g.iloc[-1]-1), 100*(g/np.maximum(g.cummax(), 1)-1).min()]
PFC = ["Mean %", "SD %", "Worst month %", "Best month %", "Sharpe (monthly)", "Sharpe (annualised)", "36-month growth %", "Max drawdown %"]
W = pd.DataFrame({"Portfolio 1 (Balanced)": [.25, .25, .25, .25], "Portfolio 2 (Defensive)": [.10, .35, .35, .20]}, index=list(A.values())); assert np.allclose(W.sum(), 1)
pf = rt @ W
T["assets"] = pd.DataFrame([[c]+perf(rt[c]) for c in rt], columns=["Asset"]+PFC); T["portfolios"] = pd.DataFrame([[c]+perf(pf[c]) for c in pf], columns=["Portfolio"]+PFC)
T["weights"] = W.rename_axis("Asset").reset_index(); T["correlation"] = rt.corr().rename_axis("Asset").reset_index(); Sg = rt.cov(); dv = []
for c in W:
    s1, wa = pf[c].std(), (W[c]*rt.std()).sum(); dv.append([c, 100*wa, 100*s1, 100*(1-s1/wa)]+list(100*W[c]*(Sg@W[c])/s1**2))
T["diversification"] = pd.DataFrame(dv, columns=["Portfolio", "Weighted average SD %", "Actual SD %", "Risk reduction %"]+[f"Risk share: {a} %" for a in A.values()])
T["corr_p"] = pd.DataFrame([[a, b, *stats.pearsonr(rt[a], rt[b])] for i, a in enumerate(rt) for b in list(rt)[i+1:]], columns=["Asset 1", "Asset 2", "r", "p"])
idx = np.random.default_rng(SEED).integers(0, 36, (10000, 36)); exs = lambda x: (x-rf).values[idx]; sh = lambda x: exs(x).mean(1)/exs(x).std(1, ddof=1); dS = sh(pf.iloc[:, 1])-sh(pf.iloc[:, 0])
V = dict(sharpe_diff_ci=np.percentile(dS, [2.5, 97.5]).tolist(), sharpe_p2_better=100*(dS > 0).mean(), rf_mean=100*rf.mean(), sharpe_ci={c: np.percentile(sh(pf[c]), [2.5, 97.5]).tolist() for c in pf},
         excess_return_p={c: stats.ttest_1samp(rt[c]-rf, 0)[1] for c in rt})
R.update(V); T["portfolio_monthly"] = pf.assign(Risk_Free=rf).reset_index()
for k in ["assets", "correlation", "corr_p", "weights", "portfolios", "diversification", "portfolio_monthly"]: display(T[k])
V

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.35]}); C = rt.corr(); lab = ["Equity", "Gov. bond", "T-bill", "Real estate"]
ax[0].imshow(C, cmap=div, vmin=-1, vmax=1); ax[0].grid(False); ax[0].set_xticks(range(4), lab, fontsize=8.5); ax[0].set_yticks(range(4), lab, fontsize=8.5); ax[0].set_title("(a) Correlation of monthly returns")
for i in range(4):
    for j in range(4): ax[0].text(j, i, f"{C.iloc[i, j]:.2f}", ha="center", va="center", color="white" if abs(C.iloc[i, j]) > .6 else INK)
for c, l in zip(rt, lab):
    pt = (100*rt[c].std(), 100*rt[c].mean()); ax[1].plot(*pt, "o", color=BLUE, ms=9); eq = l == "Equity"
    ax[1].annotate(l, pt, xytext=(-9 if eq else 9, 4 if l == "T-bill" else -3), ha="right" if eq else "left", textcoords="offset points")
for c, l in zip(pf, ["Portfolio 1", "Portfolio 2"]):
    pt = (100*pf[c].std(), 100*pf[c].mean()); ax[1].plot(*pt, "D", color=ORANGE, ms=9); ax[1].annotate(l, pt, xytext=(0, 9), ha="center", textcoords="offset points", weight="bold")
ax[1].axhline(100*rf.mean(), color=INK, ls="--", lw=1); ax[1].text(6.3, 100*rf.mean()+.02, "Mean risk-free rate", ha="right", fontsize=8.5)
ax[1].set(title="(b) Risk and return", xlabel="Standard deviation (% per month)", ylabel="Mean return (% per month)", xlim=(0, 6.4), ylim=(0, 1.35))
save("fig13_portfolio")

# %% [markdown]
# ## Export tables and key statistics

# %%
with pd.ExcelWriter(ROOT/"outputs"/"results_tables.xlsx", engine="openpyxl") as xw:
    for k, d in T.items():
        d.to_excel(xw, sheet_name=k[:31], index=False); ws = xw.sheets[k[:31]]; ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(60, max(12, max(12 if isinstance(c.value, float) or hasattr(c.value, "year") else len(str(c.value)) for c in col)+2))
            for c in col[1:]:
                if isinstance(c.value, float): c.number_format = "#,##0" if abs(c.value) >= 1000 else "0.0000"
                elif hasattr(c.value, "year"): c.number_format = "yyyy-mm-dd"
(ROOT/"outputs"/"key_statistics.json").write_text(json.dumps(R, indent=1, default=float))
print("Saved", len(T), "tables")
