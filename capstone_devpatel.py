import pandas as pd
# 1. LOAD AND INSPECT DATA
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print("\nFirst five rows:")
print(df.head())
print("\nDataset information:")
df.info()
print("\nMissing values:")
print(df.isnull().sum())
print("\nDescriptive statistics:")
print(df.describe())
print("\nDuplicate rows:")
print(df.duplicated().sum())
print("\nIndustry categories:")
print(df["Industry"].value_counts())

# 2. CLEAN DATA
# Standardize column names to make them easier to use
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
# Remove duplicate loans so they are not counted twice
df = df.drop_duplicates().copy()
# Convert dates and remove missing or invalid dates
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
df = df.dropna(subset=["application_date"]).copy()
# Convert money columns from text to numbers
for column in ["loan_amount", "profit"]:
    df[column] = df[column].str.replace("$", "", regex=False)
    df[column] = df[column].str.replace(",", "", regex=False)
    df[column] = pd.to_numeric(df[column], errors="coerce")
# Keep negative profits because they represent real loan losses
# Remove impossible employee counts
df = df[df["employees"] != 9999].copy()
# Keep missing regions as Unknown instead of guessing
df["region"] = df["region"].fillna("Unknown")
# Keep missing credit scores separate to avoid inventing risk data
# Fix capitalization, spaces, and industry spelling
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})
print("\nClean shape:", df.shape)
print("\nClean industry categories:")
print(df["industry"].value_counts())
print("\nRemaining missing values:")
print(df.isnull().sum())
print("\nClean descriptive statistics:")
print(df.describe())

# 3. DERIVED COLUMNS
# Mark defaulted loans as 1 and all other loans as 0
df["defaulted"] = (df["loan_status"] == "Default").astype(int)
# Group borrowers by credit score
df["credit_group"] = pd.cut(
    df["credit_score"],
    bins=[300, 599, 669, 739, 850],
    labels=["Poor", "Fair", "Good", "Very Good"]
)
# Group businesses by number of employees
df["business_size"] = pd.cut(
    df["employees"],
    bins=[-1, 10, 50, float("inf")],
    labels=["0-10", "11-50", "51+"]
)
# Calculate profit as a percentage of loan amount
df["profit_percent"] = df["profit"] / df["loan_amount"] * 100

# 4. DESCRIPTIVE SUMMARY
print("\nCredit score groups:")
print(df["credit_group"].value_counts())
print("\nBusiness size groups:")
print(df["business_size"].value_counts())
print("\nTotal bank profit:")
print(df["profit"].sum())
print("\nLoan statuses:")
print(df["loan_status"].value_counts())

import matplotlib.pyplot as plt
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["axes.labelsize"] = 12

# 5. BUSINESS QUESTION 1
# How does the default rate change as credit scores fall?
default_rates = df.groupby(
    "credit_group", observed=True
)["defaulted"].mean() * 100
print("\nDefault rate by credit score:")
print(default_rates.round(2))
plt.figure(figsize=(8, 5))
default_rates.plot(kind="bar", color="steelblue")
plt.title("Loan Default Rate by Credit Score")
plt.xlabel("Credit Score Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/default_rate.png", dpi=150, bbox_inches="tight")
plt.close()
# Borrowers with poor credit had a 27.86% default rate compared to 3.39% for borrowers with very good credit.

# 6. BUSINESS QUESTION 2
# Which industries make the bank money, and which lose it?
industry_profit = df.groupby("industry")["profit"].sum().sort_values()
print("\nTotal profit by industry:")
print(industry_profit.round(2))
plt.figure(figsize=(10, 6))
industry_profit.plot(kind="barh", color=["seagreen" if x >= 0 else "indianred" for x in industry_profit])
plt.title("Total Bank Profit by Industry")
plt.xlabel("Total Profit ($)")
plt.ylabel("Industry")
plt.axvline(0, color="black")
plt.tight_layout()
plt.savefig("charts/industry_profit.png", dpi=150, bbox_inches="tight")
plt.close()
# Technology earned the most profit at $1,920,420.64, while restaurants lost the most at $4,555,808.39.

# 7. BUSINESS QUESTION 3
# Do riskier borrowers pay enough extra interest to cover the losses?
risk_summary = df.groupby("credit_group", observed=True).agg(
    average_interest=("interest_rate", "mean"),
    total_profit=("profit", "sum"),
    average_profit=("profit", "mean")
)
print("\nInterest rates and profit by credit group:")
print(risk_summary.round(2))
plt.figure(figsize=(8, 5))
risk_summary["average_interest"].plot(kind="bar", color="steelblue")
plt.title("Average Interest Rate by Credit Score")
plt.xlabel("Credit Score Group")
plt.ylabel("Average Interest Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/interest_rates.png", dpi=150, bbox_inches="tight")
plt.close()
# Borrowers with poor credit paid an average interest rate of 14.37%, compared to 7.33% for borrowers with very good credit.
plt.figure(figsize=(8, 5))
risk_summary["average_profit"].plot(kind="bar", color=["seagreen" if x >= 0 else "indianred" for x in risk_summary["average_profit"]])
plt.title("Average Loan Profit by Credit Score")
plt.xlabel("Credit Score Group")
plt.ylabel("Average Profit per Loan ($)")
plt.axhline(0, color="black")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/risk_profit.png", dpi=150, bbox_inches="tight")
plt.close()
# Despite higher interest rates, poor-credit borrowers produced an average loss of $5,866.75 per loan.

# 8. BUSINESS QUESTION 4
# Are small businesses with fewer employees more likely
# to default on their loans than larger businesses?
size_default = df.groupby(
    "business_size", observed=True
)["defaulted"].mean() * 100
print("\nDefault rate by business size:")
print(size_default.round(2))
plt.figure(figsize=(8, 5))
size_default.plot(kind="bar", color="steelblue")
plt.title("Loan Default Rate by Business Size")
plt.xlabel("Number of Employees")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/business_size.png", dpi=150, bbox_inches="tight")
plt.close()
# Businesses with 0-10 employees had a 10.96% default rate compared to 9.16% for businesses with 51 or more employees.

# 9. SAVE CLEAN DATA
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")

