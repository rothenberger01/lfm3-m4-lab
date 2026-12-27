"""The model, not a row-count heuristic, decides when its SELECT is the answer."""
from tables import Tables,SCHEMA,QUERY,guarded_query
from shared import *

SUBMIT=tool('deliver','Выполнить финальный SELECT. Если возвращена ровно одна ячейка, её значение станет ответом пользователю и работа закончится.',sql='итоговый SELECT SQLite без пояснений')

class Delivery(Tables):
    family='sql'
    def __init__(self,k,i):
        super().__init__(k,i)
        self.system=('Ты аналитик SQLite. Схему можно получить через describe_db. '
                     'Промежуточные данные смотри через query. Для ответа пользователю вызови deliver с итоговым SELECT, возвращающим одну ячейку. '
                     'Исправляй ошибки по сообщениям базы. Не пиши пояснений.')
        self.tools=[SCHEMA,QUERY,SUBMIT]
        self.published=None
    def call(self,n,a):
        require(self.published is None,'задача уже закрыта')
        if n!='deliver':
            return super().call(n,a)
        data=guarded_query(self.state,a['sql'])
        require(len(data['columns'])==1 and len(data['rows'])==1 and not data['truncated'],'нужна одна строка и один столбец')
        cell=data['rows'][0][0]
        require(type(cell) in (int,float,str) and 0<len(str(cell).strip())<=96,'нужно одно непустое значение')
        self.published=cell
        return data
    def grade(self,h,ans):
        items=[{**c,'name':'query'} if c['name']=='deliver' else c for c in h]
        score=super().grade(items,ans)
        score['checks']['delivered']=self.published is not None
        score['checks']['value']=eq(self.published,self.goal)
        score['ok']=all(score['checks'].values())
        score['published']=self.published
        score['right_now']=eq(self.published,self.goal)
        return score
