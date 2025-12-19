"""Exhaustive, line-by-line English explanation of the Tower of London analysis script.

The goal is to explain *why* each line exists and *how* its pieces fit together. Comments
highlight variable roles, boolean conditions, helper lambdas, modules, f-strings, and
string/number handling so an instructor can teach the entire flow step by step. Every
code line below is preceded by a statement such as "This line tells Python to …" to match
the requested teaching style.
"""

# This line tells Python to load the pandas package and give it the short alias pd for easy reuse.
import pandas as pd
# This line tells Python to load the numpy package and call it np so numerical helpers are concise.
import numpy as np
# This line tells Python to import the scipy.stats submodule and nickname it st for statistical tests.
import scipy.stats as st
# This line tells Python to import seaborn, a plotting library, and shorten it to sns for quick calls.
import seaborn as sns
# This line tells Python to import the pyplot interface from matplotlib and call it plt for plots.
import matplotlib.pyplot as plt
# This line tells Python to import the warnings module that controls runtime warning behavior.
import warnings
# This line tells Python to import statsmodels.api as sm so we can call statsmodels functions succinctly.
import statsmodels.api as sm
# This line tells Python to import statsmodels.formula.api and nickname it smf for formula-based models.
import statsmodels.formula.api as smf

# This line tells Python to silence all warnings by passing the string "ignore" to filterwarnings.
warnings.filterwarnings("ignore")

# This line tells Python to read the Excel file into a DataFrame and immediately try to coerce columns to numbers.
#   pd.read_excel("londra kulesi.xlsx") loads the workbook (default: first sheet) using the provided filename.
#   .apply(pd.to_numeric, errors="ignore") walks column by column; values that look numeric become numbers, and
#   everything else stays as-is because errors="ignore" prevents failures.
df = pd.read_excel("londra kulesi.xlsx").apply(pd.to_numeric, errors="ignore")

# This line tells Python to create a list m with three column names for the main Tower of London metrics.
m = ["TOL-CS (Total Correct Points)", "TOL_RV", "TOL_ET"]

# This line tells Python to create a list extra holding additional metric column names for later analysis.
extra = ["TOL_SS", "TOL-TM (Total Moves)", "TOL_TV", "TOL_TPS"]

# This line tells Python to concatenate the m and extra lists into allv so loops can iterate over every metric once.
allv = m + extra

# This line tells Python to define sh as a lambda (anonymous function) that returns a Shapiro–Wilk p-value.
#   It accepts a Series x, drops NaN values, checks the length > 2 (boolean guard), and then runs st.shapiro.
#   If there are not enough observations, it returns np.nan; otherwise it extracts the .pvalue from the result.
sh = lambda x: st.shapiro(x.dropna()).pvalue if len(x.dropna()) > 2 else np.nan

# This line tells Python to define d as a lambda computing Cohen's d between Series a and b using a pooled variance.
d = lambda a, b: (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)

# This block tells Python to define corr as a lambda that picks Pearson or Spearman correlation based on normality.
corr = (
    lambda x, y: (
        # This line tells Python to run Pearson correlation when both Shapiro p-values exceed 0.05 (assumed normal).
        st.pearsonr(df[x], df[y])
        # This line tells Python to choose the Pearson branch only if both columns pass the Shapiro threshold.
        if sh(df[x]) > 0.05 and sh[df[y]] > 0.05
        # This line tells Python to otherwise run Spearman correlation, which is rank-based and nonparametric.
        else st.spearmanr(df[x], df[y])
    )
)

# This line tells Python to print descriptive statistics for age, GPA, and all metrics, rounded to three decimals.
print("\nDESCRIPTIVES\n", df[["age", "GPA"] + allv].describe().round(3))

# This line tells Python to announce the normality section label in the console output.
print("\nNORMALITY")
# This block tells Python to build and print a DataFrame of Shapiro p-values by gender for the main metrics.
print(
    pd.DataFrame(
        # This line tells Python to construct rows via a list comprehension: [metric, female_p, male_p] for each v in m.
        [[v, sh(df[df.gender == 0][v]), sh(df[df.gender == 1][v])] for v in m],
        # This line tells Python to name the resulting columns Var, F_p (female p), and M_p (male p).
        columns=["Var", "F_p", "M_p"],
    ).round(4)
)

# This line tells Python to announce the gender differences section before running tests.
print("\nGENDER DIFFERENCES")
# This line tells Python to initialize an empty list gd that will store [variable, p-value, effect size].
gd = []
# This line tells Python to start a loop over every metric name stored in allv.
for v in allv:
    # This line tells Python to slice female (gender == 0) values for column v and drop missing values into f.
    f = df[df.gender == 0][v].dropna()
    # This line tells Python to slice male (gender == 1) values for column v and drop missing values into g.
    g = df[df.gender == 1][v].dropna()
    # This line tells Python to proceed only when both groups have more than two observations (boolean condition).
    if len(f) > 2 and len(g) > 2:
        # This line tells Python to run a parametric t-test if both groups look normal; otherwise run Mann–Whitney U.
        p = (
            st.ttest_ind(f, g, equal_var=False).pvalue
            if (sh(f) > 0.05 and sh(g) > 0.05)
            else st.mannwhitneyu(f, g).pvalue
        )
        # This line tells Python to append the metric name, rounded p-value, and rounded Cohen's d into gd.
        gd.append([v, round(p, 4), round(d(f, g), 3)])
# This line tells Python to convert gd into a labeled DataFrame and print it.
print(pd.DataFrame(gd, columns=["Var", "p", "d"]))

# This line tells Python to print the correlations section header.
print("\nCORRELATIONS")
# This line tells Python to create the list of predictor/metric pairs: age with each metric, then GPA with each metric.
pairs = [("age", v) for v in allv] + [("GPA", v) for v in allv]
# This line tells Python to compute correlations for every pair, round them, assemble them into a DataFrame, and print it.
print(pd.DataFrame([[x, y, *np.round(corr(x, y), 4)] for x, y in pairs], columns=["X", "Y", "r", "p"]))

# This line tells Python to print the special correlations header that precedes hand-picked pairs.
print("\nSPECIAL CORRELATIONS")
# This line tells Python to loop over specific metric pairs and print their rounded correlations using the corr helper.
for a, b in [("TOL_SS", m[0]), ("TOL-TM (Total Moves)", m[0]), ("TOL_RV", "TOL_TV")]:
    print(a, b, np.round(corr(a, b), 4))

# This line tells Python to create a new column PI equal to correct points minus rule violations.
df["PI"] = df[m[0]] - df["TOL_RV"]

# This line tells Python to correlate PI with age and print the rounded result.
print("\nPI-age", np.round(corr("PI", "age"), 4))
# This line tells Python to correlate PI with GPA and print the rounded result.
print("PI-GPA", np.round(corr("PI", "GPA"), 4))
# This line tells Python to run a two-sample Welch t-test on PI by gender and print the p-value.
print(
    "PI gender p:",
    round(st.ttest_ind(df[df.gender == 0]["PI"], df[df.gender == 1]["PI"], equal_var=False).pvalue, 4),
)

# This line tells Python to print the rule-violation split section header.
print("\nRV HIGH vs LOW → CS")
# This line tells Python to compute the median of TOL_RV and store it in med for group splitting.
med = df["TOL_RV"].median()
# This block tells Python to run a Welch t-test comparing correct scores above vs. at/below the median rule violations.
print(
    "p:",
    round(
        st.ttest_ind(
            # This line tells Python to select correct scores for rows with TOL_RV greater than med.
            df[df.TOL_RV > med][m[0]],
            # This line tells Python to select correct scores for rows with TOL_RV less than or equal to med.
            df[df.TOL_RV <= med][m[0]],
            equal_var=False,
        ).pvalue,
        4,
    ),
)

# This line tells Python to print the ANOVA header for age-group comparisons.
print("\nAGE GROUP ANOVA")
# This line tells Python to copy the age and correct-score columns, dropping rows with NaNs to avoid errors.
a = df[["age", m[0]]].dropna().copy()
# This line tells Python to bin age into three quantile-based groups labeled young, middle, and old using qcut.
a["grp"] = pd.qcut(a.age, 3, labels=["young", "middle", "old"])
# This line tells Python to run a one-way ANOVA across the three groups by unpacking each group's scores into f_oneway.
F, p = st.f_oneway(*[a[m[0]][a.grp == g] for g in a.grp.unique()])
# This line tells Python to print the F statistic and p-value rounded for readability.
print("F", round(F, 3), "p", round(p, 4))

# This line tells Python to draw a correlation heatmap (including PI) with annotations and a coolwarm color map.
sns.heatmap(df[["age", "GPA"] + allv + ["PI"]].corr(), annot=True, cmap="coolwarm")
# This line tells Python to display the heatmap figure.
plt.show()

# This line tells Python to start a loop that will run normality diagnostics for every metric.
for v in allv:
    # This line tells Python to generate a QQ plot of the metric's non-null values with a reference line "s".
    sm.qqplot(df[v].dropna(), line="s")
    # This line tells Python to show the QQ plot figure.
    plt.show()
    # This line tells Python to draw a histogram of the metric's distribution.
    df[v].hist()
    # This line tells Python to show the histogram figure.
    plt.show()

# This line tells Python to print the multiple regression header describing the predictors and outcome.
print("\nMULTIPLE REGRESSION (age + RV + ET → CS)")
# This line tells Python to fit an OLS model using a formula string with quoted column names via Q(...) inside an f-string.
model = smf.ols(f"Q('{m[0]}') ~ age + Q('{m[1]}') + Q('{m[2]}')", data=df).fit()
# This line tells Python to print the regression summary table (coefficients, p-values, diagnostics).
print(model.summary())

# This line tells Python to print the alternative regression header that includes gender and GPA as predictors.
print("\nALTERNATIVE REGRESSION (age + RV + ET + gender + GPA → CS)")
# This line tells Python to fit the expanded OLS model with additional predictors, again quoting column names safely.
model2 = smf.ols(f"Q('{m[0]}') ~ age + Q('{m[1]}') + Q('{m[2]}') + gender + GPA", data=df).fit()
# This line tells Python to print the second regression's summary output.
print(model2.summary())
