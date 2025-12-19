# Tower of London Analysis Script: Line-by-Line Explanation

This document explains the Python script shared by the user line by line, focusing on **what each statement does**, **what kinds of Python objects are created (list, Series, DataFrame, boolean mask, etc.)**, and **why each piece is present**.

## Imports and Configuration
1. `import pandas as pd, numpy as np, scipy.stats as st`
   * Imports three **modules** and binds them to short **aliases**: `pd` → `pandas` (tabular data), `np` → `numpy` (arrays/math), `st` → `scipy.stats` (statistical tests). These are module-level names so every later call like `pd.read_excel` resolves to code inside those packages.
2. `import seaborn as sns, matplotlib.pyplot as plt, warnings, statsmodels.api as sm`  
   * Brings in `seaborn` for statistical plotting, `matplotlib.pyplot` as `plt` for general plotting utilities, Python's built-in `warnings` module, and the `statsmodels` API (`sm`) for statistical modeling.
3. `import statsmodels.formula.api as smf`  
   * Imports the formula-based interface from `statsmodels` as `smf`, letting you specify models with Patsy-like formulas (e.g., `y ~ x1 + x2`).
4. `warnings.filterwarnings("ignore")`
   * Calls a **function** in the `warnings` module to ignore all warnings. The string literal is a parameter specifying the filter action. This keeps the console output focused on results.

## Data Loading and Variable Setup
5. `df = pd.read_excel("londra kulesi.xlsx").apply(pd.to_numeric, errors="ignore")`
   * Left side: `df` becomes a **pandas DataFrame variable** (table-like object with columns and rows). Right side: `pd.read_excel(...)` loads the Excel file into a DataFrame; `.apply(pd.to_numeric, errors="ignore")` applies the **function** `pd.to_numeric` to each column to coerce values to numeric (floats/ints). The keyword argument `errors="ignore"` means non-numeric columns stay as they are instead of raising errors.
6. `m = ["TOL-CS (Total Correct Points)", "TOL_RV", "TOL_ET"]`
   * Creates a **list literal** assigned to variable `m`. Each element is a **string** naming a column. This serves as the primary metrics group.
7. `extra = ["TOL_SS","TOL-TM (Total Moves)","TOL_TV","TOL_TPS"]`
   * Another **list of strings** bound to `extra`, representing supplemental metrics.
8. `allv = m + extra`
   * Uses Python list **concatenation** to create a new list containing every element from `m` followed by those in `extra`. Stored in variable `allv` for later loops.

## Helper Functions
9. `sh = lambda x: st.shapiro(x.dropna()).pvalue if len(x.dropna())>2 else np.nan`
   * Defines `sh` as a **lambda function** (anonymous function object) that expects a **pandas Series** `x`. Inside: `x.dropna()` returns a Series without missing values; `len(...)>2` is a **boolean condition** requiring at least three data points. If true, it calls `st.shapiro(...)` (returns a `ShapiroResult` namedtuple) and accesses its `.pvalue` attribute (a `float`). If false, it returns `np.nan` (a special `float` for “not a number”).
10. `d = lambda a,b: (a.mean()-b.mean())/np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)`
    * Another **lambda function** named `d` that takes two numeric Series `a` and `b`. It computes a **float**: difference of means divided by the pooled standard deviation (uses `.var(ddof=1)` to request sample variance). This is Cohen’s *d* effect size.
11. `corr = lambda x,y: (st.pearsonr(df[x],df[y]) if sh(df[x])>0.05 and sh(df[y])>0.05 else st.spearmanr(df[x],df[y]))`
    * Defines `corr` as a **lambda function** taking two column-name strings `x` and `y`. The function retrieves two Series from the global DataFrame `df`. It then checks two **boolean tests** (`sh(df[x])>0.05` and `sh(df[y])>0.05`) to decide which correlation function to call: `st.pearsonr` (returns a `PearsonRResult` namedtuple of `(r, pvalue)`) if both are approximately normal, otherwise `st.spearmanr` (a `SignificanceResult` with `correlation` and `pvalue`). Either way, the return value is a tuple-like object containing coefficient and p-value.

## Descriptive Statistics
12. `print("\nDESCRIPTIVES\n", df[["age","GPA"]+allv].describe().round(3))`
    * `df[["age","GPA"]+allv]` builds a **DataFrame slice** by concatenating a literal list of column names with `allv`. `.describe()` returns another DataFrame of summary stats. `.round(3)` rounds all numeric columns to three decimals. The `print` call outputs a string label plus that stats DataFrame.

## Normality Checks by Gender
13. `print("\nNORMALITY")`  
    * Labels the normality section.
14. `print(pd.DataFrame([[v,sh(df[df.gender==0][v]),sh(df[df.gender==1][v])] for v in m], columns=["Var","F_p","M_p"]).round(4))`
   * Inner part `[... for v in m]` is a **list comprehension** producing a list of **lists**. For each string `v` in list `m`, it builds a list containing: `v` (string), `sh(df[df.gender==0][v])` and `sh(df[df.gender==1][v])` (floats). Expressions like `df.gender==0` create a **boolean Series mask**; `df[mask][v]` selects rows matching the mask and column `v`. The outer `pd.DataFrame(..., columns=[...])` constructs a new DataFrame with named columns `Var`, `F_p`, `M_p`. `.round(4)` rounds numeric entries. Finally `print` outputs the table.

## Gender Differences Tests
15. `print("\nGENDER DIFFERENCES")`  
    * Labels the gender-comparison section.
16. `gd=[]`  
    * Initializes an empty list to collect results.
17. `for v in allv:` …  
    * Loops over every metric in `allv`.
18. `f,g = df[df.gender==0][v].dropna(), df[df.gender==1][v].dropna()`
    * Uses **tuple unpacking** to assign two Series at once: `f` (female subset) and `g` (male subset) for column `v`. `dropna()` removes missing values so subsequent statistics use real numbers only.
19. `if len(f)>2 and len(g)>2:`  
    * Only proceed when each group has at least three observations.
20. `p = st.ttest_ind(f,g,equal_var=False).pvalue if (sh(f)>0.05 and sh(g)>0.05) else st.mannwhitneyu(f,g).pvalue`
    * A **conditional expression** producing a single **float** p-value. The condition `(sh(f)>0.05 and sh(g)>0.05)` checks normality for both Series. If true, it calls `st.ttest_ind` (Welch’s t-test because `equal_var=False`) and grabs `.pvalue`; otherwise it calls `st.mannwhitneyu` and takes its `.pvalue` attribute.
21. `gd.append([v, round(p,4), round(d(f,g),3)])`  
    * Records the variable, p-value (rounded to four decimals), and Cohen's *d* (rounded to three) in the `gd` list.
22. `print(pd.DataFrame(gd, columns=["Var","p","d"]))`  
    * Converts `gd` to a DataFrame and prints it with columns for variable, p-value, and effect size.

## Correlations
23. `print("\nCORRELATIONS")`  
    * Labels the correlation section.
24. `pairs=[("age",v) for v in allv] + [("GPA",v) for v in allv]`
    * Two list comprehensions create **lists of tuples**. Each tuple holds two strings (column names). The lists are concatenated to form `pairs`, used to drive a later loop.
25. `print(pd.DataFrame([[x,y,*np.round(corr(x,y),4)] for x,y in pairs], columns=["X","Y","r","p"]))`
    * List comprehension over tuples `x,y` in `pairs`. Inside, `corr(x,y)` returns a 2-element tuple; `*np.round(...,4)` **iterable-unpacks** the rounded values into the inner list. The result is a list of lists shaped for a DataFrame with columns `X`, `Y`, `r`, `p`. `print` outputs that DataFrame.

## Special Correlations
26. `print("\nSPECIAL CORRELATIONS")`  
    * Labels the special correlation section.
27. `for a,b in [("TOL_SS",m[0]),("TOL-TM (Total Moves)",m[0]),("TOL_RV","TOL_TV")]:`
    * A `for` loop iterating through a literal **list of tuples**. Each tuple provides two string variables `a` and `b` for the loop body.
28. `print(a,b,np.round(corr(a,b),4))`  
    * Prints each pair name and the corresponding correlation (coefficient and p-value) rounded to four decimals.

## Performance Index (PI)
29. `df["PI"] = df[m[0]] - df["TOL_RV"]`  
    * Creates a new column PI as the difference between total correct points and raw violations (a performance index).
30. `print("\nPI-age", np.round(corr("PI","age"),4))`  
    * Correlates PI with age and prints the rounded result.
31. `print("PI-GPA", np.round(corr("PI","GPA"),4))`  
    * Correlates PI with GPA and prints the rounded result.
32. `print("PI gender p:", round(st.ttest_ind(df[df.gender==0]["PI"], df[df.gender==1]["PI"], equal_var=False).pvalue,4))`  
    * Compares PI between genders using Welch's t-test and prints the p-value.

## Median Split Comparison
33. `print("\nRV HIGH vs LOW → CS")`  
    * Labels the median split analysis.
34. `med=df["TOL_RV"].median()`
    * Assigns `med` as a **float** median of the `TOL_RV` column by calling the Series method `.median()`.
35. `print("p:", round(st.ttest_ind(df[df.TOL_RV>med][m[0]], df[df.TOL_RV<=med][m[0]], equal_var=False).pvalue,4))`
    * Uses two **boolean masks** (`df.TOL_RV>med` and `<=med`) to split the DataFrame into high vs. low groups. Selects column `m[0]` from each group (a Series), runs Welch’s t-test, takes `.pvalue` (float), rounds to 4 decimals, and prints.

## Age Group ANOVA
36. `print("\nAGE GROUP ANOVA")`  
    * Labels the ANOVA section.
37. `a=df[["age",m[0]]].dropna().copy()`
    * Creates `a` as a **new DataFrame** subset with only `age` and `m[0]` columns. `.dropna()` removes rows containing `NaN`; `.copy()` ensures a separate object so later edits don’t affect `df`.
38. `a["grp"]=pd.qcut(a.age,3,labels=["young","middle","old"])`
    * Uses `pd.qcut` (function returning a pandas **Categorical** Series) to bin `a.age` into 3 quantiles. The result is assigned to a new column `grp` in DataFrame `a`. Labels are human-readable strings.
39. `F,p = st.f_oneway(*[a[m[0]][a.grp==g] for g in a.grp.unique()])`
    * The list comprehension builds a **list of Series**—one for each unique age group—by applying boolean mask `a.grp==g`. The `*` operator **unpacks** that list into positional arguments for `st.f_oneway` (ANOVA). The function returns two floats, which are **tuple-unpacked** into variables `F` and `p`.
40. `print("F",round(F,3),"p",round(p,4))`  
    * Prints rounded ANOVA results.

## Visualizations
41. `sns.heatmap(df[["age","GPA"]+allv+["PI"]].corr(), annot=True, cmap="coolwarm")`
    * Inside: `df[[...]].corr()` builds a DataFrame of Pearson correlation coefficients (floats). `sns.heatmap` is a **function call** that renders this numeric matrix as a colored grid. `annot=True` overlays the numeric values as text; `cmap="coolwarm"` selects the color palette.
42. `plt.show()`  
    * Displays the heatmap.
43. `for v in allv:` …  
    * Iterates over each metric for normality diagnostics.
44. `sm.qqplot(df[v].dropna(), line="s")`  
    * Generates a Q-Q plot comparing the variable's distribution to a theoretical normal distribution (line="s" adds a reference line).
45. `plt.show()`  
    * Displays the Q-Q plot.
46. `df[v].hist()`  
    * Draws a histogram of the variable.
47. `plt.show()`  
    * Displays the histogram.

## Regression Models
48. `print("\nMULTIPLE REGRESSION (age + RV + ET → CS)")`  
    * Labels the first regression analysis.
49. `model = smf.ols(f"Q('{m[0]}') ~ age + Q('{m[1]}') + Q('{m[2]}')", data=df).fit()`  
    * Fits an OLS regression predicting total correct points from age, raw violations, and extra time. The `Q()` function safely escapes column names with spaces.
50. `print(model.summary())`  
    * Prints a detailed regression summary (coefficients, p-values, R-squared, diagnostics).
51. `print("\nALTERNATIVE REGRESSION (age + RV + ET + gender + GPA → CS)")`  
    * Labels the second regression analysis.
52. `model2 = smf.ols(f"Q('{m[0]}') ~ age + Q('{m[1]}') + Q('{m[2]}') + gender + GPA", data=df).fit()`  
    * Fits an extended OLS model adding gender and GPA as predictors.
53. `print(model2.summary())`  
    * Prints the summary for the extended model.

## Key Takeaways
- The script performs descriptive statistics, normality checks, group comparisons, correlations, visual diagnostics, and two regression models focused on Tower of London task metrics.
- Helper lambdas automate normality checks, effect sizes, and correlation choices based on distributional assumptions.
- Visualization blocks provide both correlation heatmaps and distribution diagnostics (Q-Q plots and histograms).
- Regression formulas use `Q('col name')` to handle spaces or special characters in column names.
