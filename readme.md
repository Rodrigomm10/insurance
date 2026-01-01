# Insurance Project


# Introduction

This is a project about predicting insurance prices via linear
regression, supervised machine learning.

``` python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as mplt
```

``` python
df = pd.read_csv("insurance_data.csv")
```

``` python
df.describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | age         | bmi         | children    | charges      |
|-------|-------------|-------------|-------------|--------------|
| count | 1338.000000 | 1338.000000 | 1338.000000 | 1338.000000  |
| mean  | 39.207025   | 30.663397   | 1.094918    | 13270.422265 |
| std   | 14.049960   | 6.098187    | 1.205493    | 12110.011237 |
| min   | 18.000000   | 15.960000   | 0.000000    | 1121.873900  |
| 25%   | 27.000000   | 26.296250   | 0.000000    | 4740.287150  |
| 50%   | 39.000000   | 30.400000   | 1.000000    | 9382.033000  |
| 75%   | 51.000000   | 34.693750   | 2.000000    | 16639.912515 |
| max   | 64.000000   | 53.130000   | 5.000000    | 63770.428010 |

</div>

``` python
df.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 1338 entries, 0 to 1337
    Data columns (total 7 columns):
     #   Column    Non-Null Count  Dtype  
    ---  ------    --------------  -----  
     0   age       1338 non-null   int64  
     1   sex       1338 non-null   object 
     2   bmi       1338 non-null   float64
     3   children  1338 non-null   int64  
     4   smoker    1338 non-null   object 
     5   region    1338 non-null   object 
     6   charges   1338 non-null   float64
    dtypes: float64(2), int64(2), object(3)
    memory usage: 73.3+ KB

``` python
sns.relplot(data= df, x = "age", y = "charges", hue= "smoker")
```

![](readme_files/figure-commonmark/cell-6-output-1.png)

``` python
sns.kdeplot(df, x = "charges", hue = "smoker")
```

![](readme_files/figure-commonmark/cell-7-output-1.png)

``` python
sns.boxplot(data= df, x = "smoker", y = "charges", hue = "region")
```

![](readme_files/figure-commonmark/cell-8-output-1.png)

``` python
df['has_children'] = df['children'].apply(lambda x: 0 if x == 0 else 1)
```

``` python
sns.boxplot(data= df, x = "smoker", y = "charges", hue = "has_children")
```

![](readme_files/figure-commonmark/cell-10-output-1.png)

``` python
import statsmodels.formula.api as smf
```

``` python
model_1 = smf.ols('charges ~ age * sex * bmi * children * smoker * region * has_children', data = df).fit()
print(model_1.summary())
```

                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:                charges   R-squared:                       0.868
    Model:                            OLS   Adj. R-squared:                  0.846
    Method:                 Least Squares   F-statistic:                     39.60
    Date:                Thu, 01 Jan 2026   Prob (F-statistic):               0.00
    Time:                        16:50:33   Log-Likelihood:                -13121.
    No. Observations:                1338   AIC:                         2.663e+04
    Df Residuals:                    1146   BIC:                         2.762e+04
    Df Model:                         191                                         
    Covariance Type:            nonrobust                                         
    ===============================================================================================================================================
                                                                                      coef    std err          t      P>|t|      [0.025      0.975]
    -----------------------------------------------------------------------------------------------------------------------------------------------
    Intercept                                                                   -1.066e+04   7943.740     -1.341      0.180   -2.62e+04    4930.109
    sex[T.male]                                                                  1176.5572   1.12e+04      0.105      0.916   -2.07e+04    2.31e+04
    smoker[T.yes]                                                               -4.248e+04   5.05e+04     -0.842      0.400   -1.42e+05    5.65e+04
    region[T.northwest]                                                          2376.2663   1.26e+04      0.189      0.850   -2.23e+04    2.71e+04
    region[T.southeast]                                                          1.084e+04   1.22e+04      0.888      0.375   -1.31e+04    3.48e+04
    region[T.southwest]                                                          9558.8234   1.14e+04      0.842      0.400   -1.27e+04    3.18e+04
    sex[T.male]:smoker[T.yes]                                                    1.109e+04   5.46e+04      0.203      0.839    -9.6e+04    1.18e+05
    sex[T.male]:region[T.northwest]                                              1.294e+04   1.72e+04      0.750      0.453   -2.09e+04    4.68e+04
    sex[T.male]:region[T.southeast]                                             -6852.0558   1.67e+04     -0.411      0.681   -3.96e+04    2.59e+04
    sex[T.male]:region[T.southwest]                                             -9064.5554   1.65e+04     -0.549      0.583   -4.14e+04    2.33e+04
    smoker[T.yes]:region[T.northwest]                                           -3.263e+04   5.85e+04     -0.558      0.577   -1.47e+05    8.21e+04
    smoker[T.yes]:region[T.southeast]                                            4.244e+04   5.37e+04      0.790      0.430   -6.29e+04    1.48e+05
    smoker[T.yes]:region[T.southwest]                                            1.683e+04   5.82e+04      0.289      0.773   -9.74e+04    1.31e+05
    sex[T.male]:smoker[T.yes]:region[T.northwest]                                3.454e+04    7.2e+04      0.479      0.632   -1.07e+05    1.76e+05
    sex[T.male]:smoker[T.yes]:region[T.southeast]                               -1.998e+04   6.04e+04     -0.331      0.741   -1.38e+05    9.85e+04
    sex[T.male]:smoker[T.yes]:region[T.southwest]                               -7.192e+04   6.89e+04     -1.044      0.297   -2.07e+05    6.32e+04
    age                                                                           403.1431    184.631      2.184      0.029      40.890     765.396
    age:sex[T.male]                                                               -47.5810    261.849     -0.182      0.856    -561.338     466.176
    age:smoker[T.yes]                                                             331.2020   1329.560      0.249      0.803   -2277.443    2939.847
    age:region[T.northwest]                                                        -1.6981    299.054     -0.006      0.995    -588.452     585.056
    age:region[T.southeast]                                                       -64.4514    293.334     -0.220      0.826    -639.983     511.081
    age:region[T.southwest]                                                      -205.2332    270.563     -0.759      0.448    -736.088     325.622
    age:sex[T.male]:smoker[T.yes]                                                -130.3026   1419.759     -0.092      0.927   -2915.921    2655.316
    age:sex[T.male]:region[T.northwest]                                          -227.5285    425.005     -0.535      0.593   -1061.404     606.347
    age:sex[T.male]:region[T.southeast]                                            50.3538    408.175      0.123      0.902    -750.501     851.208
    age:sex[T.male]:region[T.southwest]                                           190.9599    386.149      0.495      0.621    -566.678     948.598
    age:smoker[T.yes]:region[T.northwest]                                         463.0245   1510.323      0.307      0.759   -2500.284    3426.333
    age:smoker[T.yes]:region[T.southeast]                                        -941.2704   1391.620     -0.676      0.499   -3671.680    1789.139
    age:smoker[T.yes]:region[T.southwest]                                        -319.4018   1774.161     -0.180      0.857   -3800.370    3161.566
    age:sex[T.male]:smoker[T.yes]:region[T.northwest]                           -1356.0594   1984.517     -0.683      0.495   -5249.753    2537.634
    age:sex[T.male]:smoker[T.yes]:region[T.southeast]                             499.6370   1537.043      0.325      0.745   -2516.096    3515.370
    age:sex[T.male]:smoker[T.yes]:region[T.southwest]                            1953.7748   1996.918      0.978      0.328   -1964.251    5871.800
    bmi                                                                           305.6692    260.879      1.172      0.242    -206.184     817.522
    sex[T.male]:bmi                                                               -80.8557    378.618     -0.214      0.831    -823.718     662.007
    bmi:smoker[T.yes]                                                            2723.9530   2116.496      1.287      0.198   -1428.688    6876.594
    bmi:region[T.northwest]                                                      -172.5762    415.754     -0.415      0.678    -988.301     643.149
    bmi:region[T.southeast]                                                      -387.7016    377.139     -1.028      0.304   -1127.661     352.258
    bmi:region[T.southwest]                                                      -332.9800    377.953     -0.881      0.378   -1074.538     408.578
    sex[T.male]:bmi:smoker[T.yes]                                                -775.2194   2236.815     -0.347      0.729   -5163.931    3613.492
    sex[T.male]:bmi:region[T.northwest]                                          -328.6873    584.931     -0.562      0.574   -1476.344     818.969
    sex[T.male]:bmi:region[T.southeast]                                           208.7451    521.867      0.400      0.689    -815.177    1232.668
    sex[T.male]:bmi:region[T.southwest]                                           338.3810    557.018      0.607      0.544    -754.509    1431.271
    bmi:smoker[T.yes]:region[T.northwest]                                         784.7629   2351.171      0.334      0.739   -3828.319    5397.845
    bmi:smoker[T.yes]:region[T.southeast]                                       -1864.2707   2185.385     -0.853      0.394   -6152.076    2423.535
    bmi:smoker[T.yes]:region[T.southwest]                                       -1025.6369   2293.291     -0.447      0.655   -5525.156    3473.883
    sex[T.male]:bmi:smoker[T.yes]:region[T.northwest]                           -1034.4119   2722.538     -0.380      0.704   -6376.130    4307.306
    sex[T.male]:bmi:smoker[T.yes]:region[T.southeast]                             953.6377   2358.331      0.404      0.686   -3673.493    5580.768
    sex[T.male]:bmi:smoker[T.yes]:region[T.southwest]                            2387.2970   2575.990      0.927      0.354   -2666.889    7441.482
    age:bmi                                                                        -4.9218      6.067     -0.811      0.417     -16.826       6.982
    age:sex[T.male]:bmi                                                             2.0155      8.718      0.231      0.817     -15.090      19.121
    age:bmi:smoker[T.yes]                                                         -22.7349     52.866     -0.430      0.667    -126.460      80.990
    age:bmi:region[T.northwest]                                                     1.2572     10.008      0.126      0.900     -18.380      20.894
    age:bmi:region[T.southeast]                                                     3.1141      8.997      0.346      0.729     -14.538      20.766
    age:bmi:region[T.southwest]                                                     6.0562      8.833      0.686      0.493     -11.273      23.386
    age:sex[T.male]:bmi:smoker[T.yes]                                              14.7149     55.582      0.265      0.791     -94.338     123.768
    age:sex[T.male]:bmi:region[T.northwest]                                         5.9529     14.254      0.418      0.676     -22.014      33.920
    age:sex[T.male]:bmi:region[T.southeast]                                        -1.9518     12.482     -0.156      0.876     -26.443      22.539
    age:sex[T.male]:bmi:region[T.southwest]                                        -6.0954     12.667     -0.481      0.630     -30.949      18.758
    age:bmi:smoker[T.yes]:region[T.northwest]                                      -9.2283     58.578     -0.158      0.875    -124.160     105.703
    age:bmi:smoker[T.yes]:region[T.southeast]                                      39.7977     54.281      0.733      0.464     -66.704     146.299
    age:bmi:smoker[T.yes]:region[T.southwest]                                      21.7174     61.886      0.351      0.726     -99.706     143.141
    age:sex[T.male]:bmi:smoker[T.yes]:region[T.northwest]                          40.0263     71.825      0.557      0.577    -100.897     180.949
    age:sex[T.male]:bmi:smoker[T.yes]:region[T.southeast]                         -22.3876     58.187     -0.385      0.700    -136.553      91.778
    age:sex[T.male]:bmi:smoker[T.yes]:region[T.southwest]                         -63.7840     68.169     -0.936      0.350    -197.535      69.967
    children                                                                    -2578.2073   9094.347     -0.283      0.777   -2.04e+04    1.53e+04
    sex[T.male]:children                                                        -8627.3814   1.22e+04     -0.709      0.479   -3.25e+04    1.53e+04
    children:smoker[T.yes]                                                       7937.2190   1.45e+04      0.547      0.584   -2.05e+04    3.64e+04
    children:region[T.northwest]                                                 4469.1397   1.09e+04      0.411      0.681   -1.69e+04    2.58e+04
    children:region[T.southeast]                                                -4598.9716   1.15e+04     -0.399      0.690   -2.72e+04     1.8e+04
    children:region[T.southwest]                                                 5916.7297   1.02e+04      0.580      0.562   -1.41e+04    2.59e+04
    sex[T.male]:children:smoker[T.yes]                                           1.554e+04   2.86e+04      0.543      0.587   -4.06e+04    7.16e+04
    sex[T.male]:children:region[T.northwest]                                     1.207e+04    1.6e+04      0.756      0.450   -1.93e+04    4.34e+04
    sex[T.male]:children:region[T.southeast]                                     2.227e+04   1.65e+04      1.353      0.176      -1e+04    5.46e+04
    sex[T.male]:children:region[T.southwest]                                     7403.0656   1.37e+04      0.541      0.589   -1.95e+04    3.43e+04
    children:smoker[T.yes]:region[T.northwest]                                  -6.573e+04   3.14e+04     -2.096      0.036   -1.27e+05   -4199.095
    children:smoker[T.yes]:region[T.southeast]                                   4363.7619   2.94e+04      0.149      0.882   -5.33e+04     6.2e+04
    children:smoker[T.yes]:region[T.southwest]                                  -1.581e+05   8.62e+04     -1.833      0.067   -3.27e+05    1.11e+04
    sex[T.male]:children:smoker[T.yes]:region[T.northwest]                       2.024e+04   5.06e+04      0.400      0.689   -7.91e+04     1.2e+05
    sex[T.male]:children:smoker[T.yes]:region[T.southeast]                      -5.156e+04   4.11e+04     -1.255      0.210   -1.32e+05     2.9e+04
    sex[T.male]:children:smoker[T.yes]:region[T.southwest]                       1.558e+05   9.15e+04      1.703      0.089   -2.37e+04    3.35e+05
    age:children                                                                  140.0609    235.505      0.595      0.552    -322.009     602.131
    age:sex[T.male]:children                                                       26.8257    312.683      0.086      0.932    -586.669     640.321
    age:children:smoker[T.yes]                                                   -173.9099    353.910     -0.491      0.623    -868.295     520.475
    age:children:region[T.northwest]                                             -156.1326    277.124     -0.563      0.573    -699.859     387.594
    age:children:region[T.southeast]                                               49.2182    281.905      0.175      0.861    -503.890     602.326
    age:children:region[T.southwest]                                             -242.2097    265.349     -0.913      0.362    -762.835     278.415
    age:sex[T.male]:children:smoker[T.yes]                                         52.0537    717.854      0.073      0.942   -1356.403    1460.510
    age:sex[T.male]:children:region[T.northwest]                                 -134.0992    386.177     -0.347      0.728    -891.792     623.594
    age:sex[T.male]:children:region[T.southeast]                                 -338.6591    402.929     -0.840      0.401   -1129.221     451.903
    age:sex[T.male]:children:region[T.southwest]                                   15.5926    355.421      0.044      0.965    -681.756     712.941
    age:children:smoker[T.yes]:region[T.northwest]                               1109.3360    770.833      1.439      0.150    -403.067    2621.739
    age:children:smoker[T.yes]:region[T.southeast]                                -31.5397    674.437     -0.047      0.963   -1354.810    1291.731
    age:children:smoker[T.yes]:region[T.southwest]                               4069.1082   2211.009      1.840      0.066    -268.971    8407.188
    age:sex[T.male]:children:smoker[T.yes]:region[T.northwest]                  -1153.6533   1237.173     -0.932      0.351   -3581.031    1273.724
    age:sex[T.male]:children:smoker[T.yes]:region[T.southeast]                    674.5524    997.696      0.676      0.499   -1282.963    2632.068
    age:sex[T.male]:children:smoker[T.yes]:region[T.southwest]                  -4318.9190   2346.798     -1.840      0.066   -8923.421     285.583
    bmi:children                                                                  105.7295    300.910      0.351      0.725    -484.666     696.125
    sex[T.male]:bmi:children                                                      278.2653    405.825      0.686      0.493    -517.978    1074.509
    bmi:children:smoker[T.yes]                                                   -310.1493    492.861     -0.629      0.529   -1277.161     656.862
    bmi:children:region[T.northwest]                                             -109.4950    362.718     -0.302      0.763    -821.162     602.172
    bmi:children:region[T.southeast]                                               40.1887    370.748      0.108      0.914    -687.233     767.610
    bmi:children:region[T.southwest]                                             -174.2366    335.245     -0.520      0.603    -831.999     483.526
    sex[T.male]:bmi:children:smoker[T.yes]                                       -280.6786    942.806     -0.298      0.766   -2130.498    1569.140
    sex[T.male]:bmi:children:region[T.northwest]                                 -417.8608    541.554     -0.772      0.441   -1480.409     644.688
    sex[T.male]:bmi:children:region[T.southeast]                                 -642.1119    525.161     -1.223      0.222   -1672.497     388.274
    sex[T.male]:bmi:children:region[T.southwest]                                 -289.8079    452.797     -0.640      0.522   -1178.213     598.597
    bmi:children:smoker[T.yes]:region[T.northwest]                               2120.9948   1168.253      1.816      0.070    -171.160    4413.149
    bmi:children:smoker[T.yes]:region[T.southeast]                                 83.9865   1025.965      0.082      0.935   -1928.994    2096.967
    bmi:children:smoker[T.yes]:region[T.southwest]                               4774.6742   2628.872      1.816      0.070    -383.269    9932.617
    sex[T.male]:bmi:children:smoker[T.yes]:region[T.northwest]                   -817.9907   1788.354     -0.457      0.647   -4326.805    2690.824
    sex[T.male]:bmi:children:smoker[T.yes]:region[T.southeast]                   1192.5084   1370.216      0.870      0.384   -1495.906    3880.922
    sex[T.male]:bmi:children:smoker[T.yes]:region[T.southwest]                  -5031.3181   2815.941     -1.787      0.074   -1.06e+04     493.659
    age:bmi:children                                                               -5.0755      7.712     -0.658      0.511     -20.206      10.055
    age:sex[T.male]:bmi:children                                                   -0.6033     10.350     -0.058      0.954     -20.910      19.703
    age:bmi:children:smoker[T.yes]                                                  6.9417     11.737      0.591      0.554     -16.087      29.970
    age:bmi:children:region[T.northwest]                                            4.4030      9.142      0.482      0.630     -13.533      22.339
    age:bmi:children:region[T.southeast]                                            1.3357      8.986      0.149      0.882     -16.296      18.967
    age:bmi:children:region[T.southwest]                                            7.5030      8.644      0.868      0.386      -9.456      24.462
    age:sex[T.male]:bmi:children:smoker[T.yes]                                     -6.7710     23.537     -0.288      0.774     -52.952      39.409
    age:sex[T.male]:bmi:children:region[T.northwest]                                4.6288     12.921      0.358      0.720     -20.723      29.981
    age:sex[T.male]:bmi:children:region[T.southeast]                                8.6469     12.836      0.674      0.501     -16.539      33.832
    age:sex[T.male]:bmi:children:region[T.southwest]                                0.6666     11.652      0.057      0.954     -22.195      23.528
    age:bmi:children:smoker[T.yes]:region[T.northwest]                            -38.3608     28.196     -1.360      0.174     -93.683      16.961
    age:bmi:children:smoker[T.yes]:region[T.southeast]                             -4.4979     23.428     -0.192      0.848     -50.465      41.469
    age:bmi:children:smoker[T.yes]:region[T.southwest]                           -123.6322     67.428     -1.834      0.067    -255.928       8.664
    age:sex[T.male]:bmi:children:smoker[T.yes]:region[T.northwest]                 46.4318     43.104      1.077      0.282     -38.139     131.003
    age:sex[T.male]:bmi:children:smoker[T.yes]:region[T.southeast]                -10.6718     32.926     -0.324      0.746     -75.274      53.930
    age:sex[T.male]:bmi:children:smoker[T.yes]:region[T.southwest]                139.4493     72.219      1.931      0.054      -2.248     281.146
    has_children                                                                 4.144e+04   3.31e+04      1.253      0.210   -2.34e+04    1.06e+05
    sex[T.male]:has_children                                                      3.19e+04   5.43e+04      0.587      0.557   -7.47e+04    1.38e+05
    smoker[T.yes]:has_children                                                  -6104.4366   7.13e+04     -0.086      0.932   -1.46e+05    1.34e+05
    region[T.northwest]:has_children                                            -3.623e+04   4.28e+04     -0.847      0.397    -1.2e+05    4.77e+04
    region[T.southeast]:has_children                                                -2e+04   4.29e+04     -0.467      0.641   -1.04e+05    6.41e+04
    region[T.southwest]:has_children                                            -5.359e+04   3.86e+04     -1.389      0.165   -1.29e+05    2.21e+04
    sex[T.male]:smoker[T.yes]:has_children                                      -6.275e+04   1.35e+05     -0.466      0.641   -3.27e+05    2.01e+05
    sex[T.male]:region[T.northwest]:has_children                                -6.106e+04   6.77e+04     -0.901      0.368   -1.94e+05    7.18e+04
    sex[T.male]:region[T.southeast]:has_children                                -6.749e+04   6.67e+04     -1.012      0.312   -1.98e+05    6.34e+04
    sex[T.male]:region[T.southwest]:has_children                                -1.757e+04    6.1e+04     -0.288      0.773   -1.37e+05    1.02e+05
    smoker[T.yes]:region[T.northwest]:has_children                               4.763e+05   1.73e+05      2.749      0.006    1.36e+05    8.16e+05
    smoker[T.yes]:region[T.southeast]:has_children                              -1.043e+05   1.51e+05     -0.688      0.491   -4.01e+05    1.93e+05
    smoker[T.yes]:region[T.southwest]:has_children                               5.099e+05   2.74e+05      1.862      0.063   -2.73e+04    1.05e+06
    sex[T.male]:smoker[T.yes]:region[T.northwest]:has_children                  -2.948e+05   2.58e+05     -1.140      0.254   -8.02e+05    2.12e+05
    sex[T.male]:smoker[T.yes]:region[T.southeast]:has_children                   2.542e+05   1.96e+05      1.295      0.196   -1.31e+05    6.39e+05
    sex[T.male]:smoker[T.yes]:region[T.southwest]:has_children                  -4.615e+05   3.11e+05     -1.482      0.139   -1.07e+06     1.5e+05
    age:has_children                                                            -1350.8259    875.895     -1.542      0.123   -3069.363     367.711
    age:sex[T.male]:has_children                                                   90.3483   1348.745      0.067      0.947   -2555.938    2736.635
    age:smoker[T.yes]:has_children                                                305.4149   1862.333      0.164      0.870   -3348.549    3959.379
    age:region[T.northwest]:has_children                                         1008.1801   1110.005      0.908      0.364   -1169.690    3186.050
    age:region[T.southeast]:has_children                                          683.0300   1078.378      0.633      0.527   -1432.787    2798.847
    age:region[T.southwest]:has_children                                         1841.8601   1016.418      1.812      0.070    -152.389    3836.109
    age:sex[T.male]:smoker[T.yes]:has_children                                   -767.7480   3583.221     -0.214      0.830   -7798.156    6262.660
    age:sex[T.male]:region[T.northwest]:has_children                              664.8955   1658.759      0.401      0.689   -2589.650    3919.441
    age:sex[T.male]:region[T.southeast]:has_children                              861.2973   1631.388      0.528      0.598   -2339.545    4062.139
    age:sex[T.male]:region[T.southwest]:has_children                             -554.9326   1523.136     -0.364      0.716   -3543.380    2433.515
    age:smoker[T.yes]:region[T.northwest]:has_children                          -9450.8912   4223.928     -2.237      0.025   -1.77e+04   -1163.392
    age:smoker[T.yes]:region[T.southeast]:has_children                           2018.5023   3417.488      0.591      0.555   -4686.734    8723.738
    age:smoker[T.yes]:region[T.southwest]:has_children                          -1.306e+04   6942.847     -1.881      0.060   -2.67e+04     563.996
    age:sex[T.male]:smoker[T.yes]:region[T.northwest]:has_children               1.089e+04   6317.623      1.725      0.085   -1500.473    2.33e+04
    age:sex[T.male]:smoker[T.yes]:region[T.southeast]:has_children              -3201.1294   4762.598     -0.672      0.502   -1.25e+04    6143.261
    age:sex[T.male]:smoker[T.yes]:region[T.southwest]:has_children               1.249e+04   7954.385      1.570      0.117   -3118.864    2.81e+04
    bmi:has_children                                                            -1244.8941   1110.682     -1.121      0.263   -3424.092     934.304
    sex[T.male]:bmi:has_children                                                -1109.2534   1842.908     -0.602      0.547   -4725.106    2506.599
    bmi:smoker[T.yes]:has_children                                               -255.7947   2674.836     -0.096      0.924   -5503.921    4992.331
    bmi:region[T.northwest]:has_children                                         1075.5688   1440.441      0.747      0.455   -1750.628    3901.765
    bmi:region[T.southeast]:has_children                                          751.1694   1387.604      0.541      0.588   -1971.360    3473.698
    bmi:region[T.southwest]:has_children                                         1361.8221   1294.841      1.052      0.293   -1178.702    3902.346
    sex[T.male]:bmi:smoker[T.yes]:has_children                                   1647.7294   4679.715      0.352      0.725   -7534.040    1.08e+04
    sex[T.male]:bmi:region[T.northwest]:has_children                             1949.2178   2320.322      0.840      0.401   -2603.338    6501.773
    sex[T.male]:bmi:region[T.southeast]:has_children                             2195.5385   2175.211      1.009      0.313   -2072.303    6463.380
    sex[T.male]:bmi:region[T.southwest]:has_children                              905.3606   2065.036      0.438      0.661   -3146.316    4957.037
    bmi:smoker[T.yes]:region[T.northwest]:has_children                          -1.438e+04   6601.466     -2.178      0.030   -2.73e+04   -1424.255
    bmi:smoker[T.yes]:region[T.southeast]:has_children                           3313.9365   5479.396      0.605      0.545   -7436.836    1.41e+04
    bmi:smoker[T.yes]:region[T.southwest]:has_children                          -1.482e+04   8459.237     -1.752      0.080   -3.14e+04    1777.674
    sex[T.male]:bmi:smoker[T.yes]:region[T.northwest]:has_children               9031.4975   9435.627      0.957      0.339   -9481.545    2.75e+04
    sex[T.male]:bmi:smoker[T.yes]:region[T.southeast]:has_children              -7010.0980   6833.458     -1.026      0.305   -2.04e+04    6397.394
    sex[T.male]:bmi:smoker[T.yes]:region[T.southwest]:has_children               1.497e+04   9735.383      1.538      0.124   -4128.346    3.41e+04
    age:bmi:has_children                                                           42.6860     28.720      1.486      0.137     -13.663      99.035
    age:sex[T.male]:bmi:has_children                                               -2.1505     45.190     -0.048      0.962     -90.814      86.513
    age:bmi:smoker[T.yes]:has_children                                             -1.4639     67.070     -0.022      0.983    -133.057     130.129
    age:bmi:region[T.northwest]:has_children                                      -30.4527     36.755     -0.829      0.408    -102.568      41.663
    age:bmi:region[T.southeast]:has_children                                      -27.3427     34.330     -0.796      0.426     -94.699      40.014
    age:bmi:region[T.southwest]:has_children                                      -51.1883     33.418     -1.532      0.126    -116.755      14.379
    age:sex[T.male]:bmi:smoker[T.yes]:has_children                                 32.4951    122.043      0.266      0.790    -206.958     271.948
    age:sex[T.male]:bmi:region[T.northwest]:has_children                          -19.7341     56.141     -0.352      0.725    -129.886      90.417
    age:sex[T.male]:bmi:region[T.southeast]:has_children                          -25.0833     52.673     -0.476      0.634    -128.430      78.264
    age:sex[T.male]:bmi:region[T.southwest]:has_children                            8.6235     50.822      0.170      0.865     -91.091     108.338
    age:bmi:smoker[T.yes]:region[T.northwest]:has_children                        293.6557    161.822      1.815      0.070     -23.844     611.155
    age:bmi:smoker[T.yes]:region[T.southeast]:has_children                        -62.1148    123.142     -0.504      0.614    -303.724     179.494
    age:bmi:smoker[T.yes]:region[T.southwest]:has_children                        383.6788    212.322      1.807      0.071     -32.905     800.263
    age:sex[T.male]:bmi:smoker[T.yes]:region[T.northwest]:has_children           -363.9194    228.932     -1.590      0.112    -813.093      85.254
    age:sex[T.male]:bmi:smoker[T.yes]:region[T.southeast]:has_children             76.4249    163.660      0.467      0.641    -244.682     397.532
    age:sex[T.male]:bmi:smoker[T.yes]:region[T.southwest]:has_children           -405.2185    246.443     -1.644      0.100    -888.748      78.311
    children:has_children                                                       -2578.2073   9094.347     -0.283      0.777   -2.04e+04    1.53e+04
    sex[T.male]:children:has_children                                           -8627.3814   1.22e+04     -0.709      0.479   -3.25e+04    1.53e+04
    children:smoker[T.yes]:has_children                                          7937.2190   1.45e+04      0.547      0.584   -2.05e+04    3.64e+04
    children:region[T.northwest]:has_children                                    4469.1397   1.09e+04      0.411      0.681   -1.69e+04    2.58e+04
    children:region[T.southeast]:has_children                                   -4598.9716   1.15e+04     -0.399      0.690   -2.72e+04     1.8e+04
    children:region[T.southwest]:has_children                                    5916.7297   1.02e+04      0.580      0.562   -1.41e+04    2.59e+04
    sex[T.male]:children:smoker[T.yes]:has_children                              1.554e+04   2.86e+04      0.543      0.587   -4.06e+04    7.16e+04
    sex[T.male]:children:region[T.northwest]:has_children                        1.207e+04    1.6e+04      0.756      0.450   -1.93e+04    4.34e+04
    sex[T.male]:children:region[T.southeast]:has_children                        2.227e+04   1.65e+04      1.353      0.176      -1e+04    5.46e+04
    sex[T.male]:children:region[T.southwest]:has_children                        7403.0656   1.37e+04      0.541      0.589   -1.95e+04    3.43e+04
    children:smoker[T.yes]:region[T.northwest]:has_children                     -6.573e+04   3.14e+04     -2.096      0.036   -1.27e+05   -4199.095
    children:smoker[T.yes]:region[T.southeast]:has_children                      4363.7619   2.94e+04      0.149      0.882   -5.33e+04     6.2e+04
    children:smoker[T.yes]:region[T.southwest]:has_children                     -1.581e+05   8.62e+04     -1.833      0.067   -3.27e+05    1.11e+04
    sex[T.male]:children:smoker[T.yes]:region[T.northwest]:has_children          2.024e+04   5.06e+04      0.400      0.689   -7.91e+04     1.2e+05
    sex[T.male]:children:smoker[T.yes]:region[T.southeast]:has_children         -5.156e+04   4.11e+04     -1.255      0.210   -1.32e+05     2.9e+04
    sex[T.male]:children:smoker[T.yes]:region[T.southwest]:has_children          1.558e+05   9.15e+04      1.703      0.089   -2.37e+04    3.35e+05
    age:children:has_children                                                     140.0609    235.505      0.595      0.552    -322.009     602.131
    age:sex[T.male]:children:has_children                                          26.8257    312.683      0.086      0.932    -586.669     640.321
    age:children:smoker[T.yes]:has_children                                      -173.9099    353.910     -0.491      0.623    -868.295     520.475
    age:children:region[T.northwest]:has_children                                -156.1326    277.124     -0.563      0.573    -699.859     387.594
    age:children:region[T.southeast]:has_children                                  49.2182    281.905      0.175      0.861    -503.890     602.326
    age:children:region[T.southwest]:has_children                                -242.2097    265.349     -0.913      0.362    -762.835     278.415
    age:sex[T.male]:children:smoker[T.yes]:has_children                            52.0537    717.854      0.073      0.942   -1356.403    1460.510
    age:sex[T.male]:children:region[T.northwest]:has_children                    -134.0992    386.177     -0.347      0.728    -891.792     623.594
    age:sex[T.male]:children:region[T.southeast]:has_children                    -338.6591    402.929     -0.840      0.401   -1129.221     451.903
    age:sex[T.male]:children:region[T.southwest]:has_children                      15.5926    355.421      0.044      0.965    -681.756     712.941
    age:children:smoker[T.yes]:region[T.northwest]:has_children                  1109.3360    770.833      1.439      0.150    -403.067    2621.739
    age:children:smoker[T.yes]:region[T.southeast]:has_children                   -31.5397    674.437     -0.047      0.963   -1354.810    1291.731
    age:children:smoker[T.yes]:region[T.southwest]:has_children                  4069.1082   2211.009      1.840      0.066    -268.971    8407.188
    age:sex[T.male]:children:smoker[T.yes]:region[T.northwest]:has_children     -1153.6533   1237.173     -0.932      0.351   -3581.031    1273.724
    age:sex[T.male]:children:smoker[T.yes]:region[T.southeast]:has_children       674.5524    997.696      0.676      0.499   -1282.963    2632.068
    age:sex[T.male]:children:smoker[T.yes]:region[T.southwest]:has_children     -4318.9190   2346.798     -1.840      0.066   -8923.421     285.583
    bmi:children:has_children                                                     105.7295    300.910      0.351      0.725    -484.666     696.125
    sex[T.male]:bmi:children:has_children                                         278.2653    405.825      0.686      0.493    -517.978    1074.509
    bmi:children:smoker[T.yes]:has_children                                      -310.1493    492.861     -0.629      0.529   -1277.161     656.862
    bmi:children:region[T.northwest]:has_children                                -109.4950    362.718     -0.302      0.763    -821.162     602.172
    bmi:children:region[T.southeast]:has_children                                  40.1887    370.748      0.108      0.914    -687.233     767.610
    bmi:children:region[T.southwest]:has_children                                -174.2366    335.245     -0.520      0.603    -831.999     483.526
    sex[T.male]:bmi:children:smoker[T.yes]:has_children                          -280.6786    942.806     -0.298      0.766   -2130.498    1569.140
    sex[T.male]:bmi:children:region[T.northwest]:has_children                    -417.8608    541.554     -0.772      0.441   -1480.409     644.688
    sex[T.male]:bmi:children:region[T.southeast]:has_children                    -642.1119    525.161     -1.223      0.222   -1672.497     388.274
    sex[T.male]:bmi:children:region[T.southwest]:has_children                    -289.8079    452.797     -0.640      0.522   -1178.213     598.597
    bmi:children:smoker[T.yes]:region[T.northwest]:has_children                  2120.9948   1168.253      1.816      0.070    -171.160    4413.149
    bmi:children:smoker[T.yes]:region[T.southeast]:has_children                    83.9865   1025.965      0.082      0.935   -1928.994    2096.967
    bmi:children:smoker[T.yes]:region[T.southwest]:has_children                  4774.6742   2628.872      1.816      0.070    -383.269    9932.617
    sex[T.male]:bmi:children:smoker[T.yes]:region[T.northwest]:has_children      -817.9907   1788.354     -0.457      0.647   -4326.805    2690.824
    sex[T.male]:bmi:children:smoker[T.yes]:region[T.southeast]:has_children      1192.5084   1370.216      0.870      0.384   -1495.906    3880.922
    sex[T.male]:bmi:children:smoker[T.yes]:region[T.southwest]:has_children     -5031.3181   2815.941     -1.787      0.074   -1.06e+04     493.659
    age:bmi:children:has_children                                                  -5.0755      7.712     -0.658      0.511     -20.206      10.055
    age:sex[T.male]:bmi:children:has_children                                      -0.6033     10.350     -0.058      0.954     -20.910      19.703
    age:bmi:children:smoker[T.yes]:has_children                                     6.9417     11.737      0.591      0.554     -16.087      29.970
    age:bmi:children:region[T.northwest]:has_children                               4.4030      9.142      0.482      0.630     -13.533      22.339
    age:bmi:children:region[T.southeast]:has_children                               1.3357      8.986      0.149      0.882     -16.296      18.967
    age:bmi:children:region[T.southwest]:has_children                               7.5030      8.644      0.868      0.386      -9.456      24.462
    age:sex[T.male]:bmi:children:smoker[T.yes]:has_children                        -6.7710     23.537     -0.288      0.774     -52.952      39.409
    age:sex[T.male]:bmi:children:region[T.northwest]:has_children                   4.6289     12.921      0.358      0.720     -20.723      29.981
    age:sex[T.male]:bmi:children:region[T.southeast]:has_children                   8.6469     12.836      0.674      0.501     -16.539      33.832
    age:sex[T.male]:bmi:children:region[T.southwest]:has_children                   0.6665     11.652      0.057      0.954     -22.195      23.528
    age:bmi:children:smoker[T.yes]:region[T.northwest]:has_children               -38.3608     28.196     -1.360      0.174     -93.683      16.961
    age:bmi:children:smoker[T.yes]:region[T.southeast]:has_children                -4.4979     23.428     -0.192      0.848     -50.465      41.469
    age:bmi:children:smoker[T.yes]:region[T.southwest]:has_children              -123.6322     67.428     -1.834      0.067    -255.928       8.664
    age:sex[T.male]:bmi:children:smoker[T.yes]:region[T.northwest]:has_children    46.4318     43.104      1.077      0.282     -38.139     131.003
    age:sex[T.male]:bmi:children:smoker[T.yes]:region[T.southeast]:has_children   -10.6718     32.926     -0.324      0.746     -75.274      53.930
    age:sex[T.male]:bmi:children:smoker[T.yes]:region[T.southwest]:has_children   139.4493     72.219      1.931      0.054      -2.248     281.146
    ==============================================================================
    Omnibus:                      715.494   Durbin-Watson:                   2.022
    Prob(Omnibus):                  0.000   Jarque-Bera (JB):             4733.229
    Skew:                           2.467   Prob(JB):                         0.00
    Kurtosis:                      10.782   Cond. No.                     1.45e+16
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
    [2] The smallest eigenvalue is 1.19e-22. This might indicate that there are
    strong multicollinearity problems or that the design matrix is singular.
