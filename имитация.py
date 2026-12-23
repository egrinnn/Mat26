
import numpy as np
import pandas as pd


# 1. Исходные данные проекта


SEED = 20261217
N_SIMULATIONS = 10_000

# Количество инструментов
N_TOOLS = 60

# Количество дней в месяце и месяцев в году
DAYS_IN_MONTH = 30
MONTHS_IN_YEAR = 12

# Средняя стоимость аренды одного инструмента за день
BASE_TARIFF = 675

# Постоянные ежемесячные расходы
BASE_FIXED_COSTS = 181_000

# Первоначальные инвестиции
BASE_INVESTMENT = 1_779_000

# Плановая загрузка по годам: 2027–2030
UTILIZATION = np.array([0.27, 0.33, 0.35, 0.36])

# Ежегодный рост тарифов и постоянных расходов
TARIFF_GROWTH = 0.05
FIXED_COST_GROWTH = 0.06


# 2. Создание генератора случайных чисел


rng = np.random.default_rng(SEED)



# 3. Функция треугольного распределения


def triangular_random(minimum, mode, maximum, size):
    """
    Генерирует случайные значения
    с помощью треугольного распределения.
    """

    u = rng.random(size)

    f = (mode - minimum) / (maximum - minimum)

    result = np.where(
        u < f,
        minimum + np.sqrt(
            u * (maximum - minimum) * (mode - minimum)
        ),
        maximum - np.sqrt(
            (1 - u) * (maximum - minimum) * (maximum - mode)
        )
    )

    return result



# 4. Генерация случайных факторов


# Множитель спроса
demand_multiplier = triangular_random(
    0.85, 1.00, 1.15, N_SIMULATIONS
)

# Множитель тарифа аренды
tariff_multiplier = triangular_random(
    0.90, 1.00, 1.10, N_SIMULATIONS
)

# Доля переменных расходов
variable_cost_share = triangular_random(
    0.16, 0.185, 0.22, N_SIMULATIONS
)

# Множитель постоянных расходов
fixed_cost_multiplier = triangular_random(
    0.90, 1.00, 1.15, N_SIMULATIONS
)

# Множитель первоначальных инвестиций
investment_multiplier = triangular_random(
    0.90, 1.00, 1.15, N_SIMULATIONS
)

# Ставка дисконтирования
discount_rate = triangular_random(
    0.16, 0.18, 0.22, N_SIMULATIONS
)



# 5. Расчёт показателей для каждого сценария


results = []

for i in range(N_SIMULATIONS):

    # Первоначальные инвестиции в конкретном сценарии
    investment = BASE_INVESTMENT * investment_multiplier[i]

    # Списки для хранения годовых показателей
    revenues = []
    cash_flows = []

    for year in range(4):

        # Загрузка оборудования с учётом случайного спроса
        utilization = UTILIZATION[year] * demand_multiplier[i]

        # Стоимость аренды с учётом ежегодного роста
        tariff = (
            BASE_TARIFF
            * tariff_multiplier[i]
            * (1 + TARIFF_GROWTH) ** year
        )

        # Постоянные расходы за месяц
        fixed_costs_month = (
            BASE_FIXED_COSTS
            * fixed_cost_multiplier[i]
            * (1 + FIXED_COST_GROWTH) ** year
        )

        # Выручка за год
        revenue = (
            N_TOOLS
            * DAYS_IN_MONTH
            * MONTHS_IN_YEAR
            * utilization
            * tariff
        )

        # Переменные расходы за год
        variable_costs = revenue * variable_cost_share[i]

        # Постоянные расходы за год
        fixed_costs_year = fixed_costs_month * MONTHS_IN_YEAR

        # Операционный денежный поток
        cash_flow = revenue - variable_costs - fixed_costs_year

        revenues.append(revenue)
        cash_flows.append(cash_flow)

    # ======================================
    # 6. Расчёт NPV
    # ======================================

    npv = -investment

    for year in range(4):
        npv += cash_flows[year] / (
            (1 + discount_rate[i]) ** (year + 1)
        )

    # ======================================
    # 7. Расчёт срока окупаемости
    # ======================================

    # Если инвестиции окупаются в первый год
    if cash_flows[0] >= investment:
        payback_months = (
            investment / cash_flows[0] * MONTHS_IN_YEAR
        )

    # Если окупаемость происходит во второй год
    else:
        remaining_investment = investment - cash_flows[0]

        payback_months = (
            MONTHS_IN_YEAR
            + remaining_investment / cash_flows[1] * MONTHS_IN_YEAR
        )

    # Сохранение результатов сценария
    results.append({
        "Номер сценария": i + 1,
        "Множитель спроса": demand_multiplier[i],
        "Множитель тарифа": tariff_multiplier[i],
        "Доля переменных расходов": variable_cost_share[i],
        "Множитель постоянных расходов": fixed_cost_multiplier[i],
        "Множитель инвестиций": investment_multiplier[i],
        "Ставка дисконтирования": discount_rate[i],
        "NPV": npv,
        "Окупаемость, месяцев": payback_months,
        "Выручка 2027": revenues[0],
        "Денежный поток 2027": cash_flows[0],
        "Выручка 2028": revenues[1],
        "Денежный поток 2028": cash_flows[1],
        "Выручка 2029": revenues[2],
        "Денежный поток 2029": cash_flows[2],
        "Выручка 2030": revenues[3],
        "Денежный поток 2030": cash_flows[3]
    })



# 8. Формирование таблицы результатов


df = pd.DataFrame(results)


# 9. Статистический анализ результатов


print("РЕЗУЛЬТАТЫ ИМИТАЦИОННОГО МОДЕЛИРОВАНИЯ")
print("=" * 50)

print(f"Количество сценариев: {N_SIMULATIONS}")

print("\nNPV:")
print(f"Среднее значение: {df['NPV'].mean():,.2f} руб.")
print(f"Медиана: {df['NPV'].median():,.2f} руб.")
print(f"10-й процентиль: {df['NPV'].quantile(0.10):,.2f} руб.")
print(f"90-й процентиль: {df['NPV'].quantile(0.90):,.2f} руб.")

probability_positive_npv = (df["NPV"] > 0).mean() * 100

print(
    f"Вероятность положительного NPV: "
    f"{probability_positive_npv:.2f}%"
)

print("\nСРОК ОКУПАЕМОСТИ:")
print(
    f"Среднее значение: "
    f"{df['Окупаемость, месяцев'].mean():.2f} месяцев"
)

print(
    f"Медиана: "
    f"{df['Окупаемость, месяцев'].median():.2f} месяцев"
)

print(
    f"10-й процентиль: "
    f"{df['Окупаемость, месяцев'].quantile(0.10):.2f} месяцев"
)

print(
    f"90-й процентиль: "
    f"{df['Окупаемость, месяцев'].quantile(0.90):.2f} месяцев"
)

probability_payback_36 = (
    df["Окупаемость, месяцев"] <= 36
).mean() * 100

print(
    f"Вероятность окупаемости за 36 месяцев: "
    f"{probability_payback_36:.2f}%"
)



# 10. Медианный прогноз на 2027–2030 годы


print("\nМЕДИАННЫЙ ПРОГНОЗ")

for year in range(2027, 2031):

    revenue_column = f"Выручка {year}"
    cashflow_column = f"Денежный поток {year}"

    median_revenue = df[revenue_column].median()
    median_cashflow = df[cashflow_column].median()

    print(f"\n{year} год:")
    print(f"Выручка: {median_revenue:,.2f} руб.")
    print(f"Денежный поток: {median_cashflow:,.2f} руб.")



# 11. Сохранение результатов в Excel


df.to_excel(
    "Результаты_имитационного_моделирования.xlsx",
    index=False
)

print("\nТаблица всех сценариев сохранена в Excel.")
