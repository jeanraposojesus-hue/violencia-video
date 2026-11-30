# Divisao 70/15/15 (por grupo, estratificada por classe x formato)

1996 videos validos, semente 42.

## Videos por conjunto e classe

| split   |   NonViolence |   Violence |   Total |   % do total |
|:--------|--------------:|-----------:|--------:|-------------:|
| train   |           699 |        700 |    1399 |         70.1 |
| val     |           151 |        148 |     299 |         15   |
| test    |           149 |        149 |     298 |         14.9 |
| Total   |           999 |        997 |    1996 |        100   |

## Por classe e formato

| split   |   ('NonViolence', '224_fmp4') |   ('NonViolence', 'original') |   ('Violence', '224_fmp4') |   ('Violence', 'original') |
|:--------|------------------------------:|------------------------------:|---------------------------:|---------------------------:|
| train   |                           525 |                           174 |                        141 |                        559 |
| val     |                           113 |                            38 |                         29 |                        119 |
| test    |                           111 |                            38 |                         29 |                        120 |

## Grupos

| split   |   grupos |   videos_em_grupos_multiplos |
|:--------|---------:|-----------------------------:|
| train   |     1211 |                          266 |
| val     |      263 |                           52 |
| test    |      249 |                           63 |

## Ambiente

| split   |   externo |   indefinido |   interno |   nao rotulado |
|:--------|----------:|-------------:|----------:|---------------:|
| train   |         0 |            0 |         0 |           1399 |
| val     |         0 |            0 |         0 |            299 |
| test    |       135 |           22 |       141 |              0 |
