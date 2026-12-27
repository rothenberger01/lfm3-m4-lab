# Воспроизведение экспериментов Liquid

[Методика](../../docs/agentbench-method.md) · [Контрольные суммы](../../data/agentbench/inventory.json)

Запускайте из корня проекта. Для генерации нужны подключённый диск с весами и локальный LiquidChat с MLX. Путь к снимку можно указать в переменной `LIQUID_CHAT`. Браузерная серия также требует Chrome и Python с Playwright. Запуски используют учебные данные. Имена новых журналов оканчиваются на `_repeat`. Сравнение с исходными данными делайте отдельно. Время и точные ответы зависят от окружения.

## Проверка записанных действий без модели

~~~bash
py=/opt/homebrew/opt/python@3.12/bin/python3.12
for name in scene python chat sql files agenda crm studio conversation browser wide flow flow_ops wording draft_only plain delivery feedback webcheck followup live_sql
do
    "$py" -B scripts/agentbench/bench.py "$name" --verify
done
~~~

## Повторная генерация

### Задачи в 3D · 192

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py scene_repeat space:Space --n 16 --start 0 --modes bare,guide --seed 271226
~~~

### Редактирование Python · 224

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py python_repeat coding:Coding --n 16 --start 0 --modes bare,guide --seed 271226
~~~

### Общение · 192

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py chat_repeat dialog:Dialog --n 16 --start 0 --modes bare,guide --seed 271226
~~~

### Запросы SQLite · 160

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py sql_repeat tables:Tables --n 16 --start 0 --modes bare,guide --seed 271226
~~~

### Файлы · 160

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py files_repeat fileset:Files --n 16 --start 0 --modes bare,guide --seed 271226
~~~

### Календарь · 160

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py agenda_repeat calendar_lab:Agenda --n 16 --start 0 --modes bare,guide --seed 271226
~~~

### CRM · 192

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py crm_repeat business:Business --n 16 --start 0 --modes bare,guide --seed 271226
~~~

### 3D из разных фигур · 24

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py studio_repeat studio:Studio --n 1 --start 0 --modes bare,guide --seed 271226
~~~

### Диалог с продолжением · 96

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py conversation_repeat customers:Customer --n 12 --start 0 --modes bare,guide --seed 271226
~~~

### Локальный Chrome · 96

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py browser_repeat browser_lab:Browser --n 8 --start 0 --modes bare,guide --seed 271226
~~~

### Лимит 1 024 токена · 104

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py wide_repeat interventions:WideSpace,interventions:WideCode --n 4 --start 0 --modes bare,guide --seed 271226
~~~

### Явный порядок работы · 144

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py flow_repeat interventions:EditSpace,interventions:EditCode,interventions:EditSQL --n 8 --start 0 --modes flow --seed 271226
~~~

### Порядок работы в офисных задачах · 96

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py flow_ops_repeat interventions:EditFiles,interventions:EditDialog,interventions:EditBusiness,interventions:EditAgenda --n 8 --start 0 --modes flow --seed 271226 --kinds invoice,mask,version,protect,reminder,private,delay,conditional,linked,race,switch,balance
~~~

### Другие формулировки · 240

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py wording_repeat paraphrases:PSpace,paraphrases:PCode,paraphrases:PDialog,paraphrases:PSQL,paraphrases:PFiles,paraphrases:PAgenda,paraphrases:PCRM --n 16 --start 0 --modes guide --seed 271226 --kinds block,finish,normalize,dedup,pickup,directions,reminder,count,lookup,rename,mask,exact,quantity,conditional,balance
~~~

### Без кнопки отправки · 128

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py draft_only_repeat interventions:DraftOnly --n 16 --start 0 --modes bare,guide --seed 271226 --kinds delay,reminder,private,directions
~~~

### Текст без JSON-кавычек · 64

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py plain_repeat interventions:PlainFiles --n 16 --start 0 --modes bare,guide --seed 271226 --kinds mask,invoice
~~~

### Вывод через deliver · 80

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py delivery_repeat delivery:Delivery --n 16 --start 0 --modes guide --seed 271226
~~~

### Ошибки и контроль чтения · 96

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py feedback_repeat feedback:RecheckAgenda,feedback:RecheckSpace,feedback:RecheckDialog --n 16 --start 0 --modes guide --seed 271226 --kinds race,translate,stack,gap,reminder,private
~~~

### Проверка результата в Chrome · 24

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py webcheck_repeat second:BrowserGuide --n 8 --start 0 --modes flow --seed 271226 --kinds orders,search,reserve
~~~

### Явные правила диалога · 48

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py followup_repeat second:CustomerGuide --n 12 --start 0 --modes flow --seed 271226
~~~

### Новые базы. Первая ячейка · 120

~~~bash
bash scripts/experience/local.sh ../agentbench/bench.py live_sql_repeat live_sql:LiveSQL --n 12 --start 16 --modes flow,cell --seed 271226
~~~

