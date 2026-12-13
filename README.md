# ML-инженер

Код обучения, данные, сохранённые модели и результаты PPO, SAC и TD3. Для просмотра отчёта переключитесь на ветку analyst.

В отдельном окружении Python 3.12 выполните из корня проекта

```sh
python -m pip install -r requirements-training.txt -r requirements.txt
python -m unittest discover -s tests -v
python compare.py
python -m research.short_horizon.conc31 train ppo 0 2026 250 125
```

Короткий запуск создаёт каталог runs с двумя контрольными точками. Пример вывода находится в results/ppo_demo. Повторный запуск требует нового каталога. Для основных опытов используйте 16000 1000 вместо 250 125, алгоритмы ppo, sac, td3, начальные значения 0–15 и годы 2023–2026. Команда python -m research.short_horizon.conc31_results walkforward требует всех промежуточных контрольных точек. В публичной версии есть экспортированные веса, исходные промежуточные каталоги runs не включены. Два длительных теста отключены по умолчанию.

compare.py объединяет годовые результаты для 12 акций из results/12stock_periodic21_walkforward.csv с расчётом IMOEX по ценам закрытия. Сценарий base, годовые перезапуски со 100 000 рублей, 2026 год по 20 октября. Для повторной оценки 12 акций предусмотрена команда python -m stock12.tools.reevaluate_trader. Результаты топ-6 находятся отдельно в results/top6_*.csv. В results/ensemble64 хранится расширение до 64 сетей и результаты эксперимента. Для расширения до 128 используйте python -m research.short_horizon.top6_128 --archive64 results/ensemble64/top6_64.zip. 

Замечания принимаются в разделе Issues этого репозитория. Не прикладывайте данные доступа.
Для сборки расчётных портфелей выполните python paper64/pack.py results/ensemble64/top6_64.zip snapshot/events.json runs/paper64. Веса собираются отдельно от моделей песочницы.
