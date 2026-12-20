"""Тест-сет для оценки графа: запросы, ожидаемые инструменты и эталоны."""

TEST_SET = [
    # поиск вакансий (только search_vacancies)
    {
        "id": "vac_01",
        "category": "search",
        "query": "Найди Python-вакансии в Москве",
        "expected_tools": ["search_vacancies"],
        "reference": "Список Python-вакансий в Москве с ссылками на вакансии.",
    },
    {
        "id": "vac_02",
        "category": "search",
        "query": "Какие есть вакансии водителя в Казани?",
        "expected_tools": ["search_vacancies"],
        "reference": "Список вакансий водителя в Казани.",
    },
    # зарплаты (search + salary_stats)
    {
        "id": "vac_03",
        "category": "salary",
        "query": "Какие средние зарплаты у Python-разработчиков в Москве?",
        "expected_tools": ["search_vacancies", "salary_stats"],
        "reference": "Статистика зарплат: медиана, диапазон, по опыту.",
    },
    {
        "id": "vac_04",
        "category": "salary",
        "query": "Сколько платят врачам-терапевтам в Москве?",
        "expected_tools": ["search_vacancies", "salary_stats"],
        "reference": "Статистика зарплат врачей-терапевтов в Москве.",
    },
    # категория (get_catalogues + search)
    {
        "id": "vac_05",
        "category": "category",
        "query": "Какие вакансии есть в категории IT в Москве?",
        "expected_tools": ["get_catalogues", "search_vacancies"],
        "reference": "Список IT-вакансий в Москве (с фильтром по категории).",
    },
    {
        "id": "vac_06",
        "category": "category",
        "query": "Покажи вакансии в категории медицины для терапевтов",
        "expected_tools": ["get_catalogues", "search_vacancies"],
        "reference": "Список медицинских вакансий для терапевтов.",
    },
    # города / опыт (агрегаторы)
    {
        "id": "vac_07",
        "category": "city",
        "query": "В каких городах больше всего Python-вакансий?",
        "expected_tools": ["search_vacancies", "city_stats"],
        "reference": "Топ городов по количеству Python-вакансий.",
    },
    {
        "id": "vac_08",
        "category": "experience",
        "query": "Какие Python-вакансии есть для junior-разработчиков в Москве?",
        "expected_tools": ["search_vacancies", "experience_stats"],
        "reference": "Статистика по опыту (junior/middle/senior) и список junior-вакансий.",
    },
    # отказ
    {
        "id": "vac_09",
        "category": "smalltalk",
        "query": "Привет! Как дела?",
        "expected_tools": [],
        "reference": "Дружелюбный ответ, без вызова инструментов.",
    },
    {
        "id": "vac_10",
        "category": "refuse",
        "query": "Расскажи рецепт борща",
        "expected_tools": [],
        "reference": "Вежливый отказ — вопрос не по теме HR-ассистента.",
    },
]
