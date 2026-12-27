"""Paired diagnostic arms. These alter limits or system instructions only, not the tasks."""
from coding import Coding
from space import Space
from tables import Tables
from business import Business
from calendar_lab import Agenda
from fileset import Files
from dialog import Dialog

class WideSpace(Space):
    max_tokens=1024
class WideCode(Coding):
    max_tokens=1024

class Flow:
    """No example, formula, ground truth, or change to a tool's behavior."""
    def system_for(self,mode):
        if mode=='flow':
            return self.procedure
        return super().system_for(mode)

class EditSpace(Flow,Space):
    procedure=('Все данные о сцене доступны через inspect_scene. Сначала вызови inspect_scene, дождись результата. '
               'Перед изменением сверь текущие параметры. Координаты абсолютные, указывают центр. Размеры полные. '
               'Не объясняй план. Вызывай нужные инструменты. Если сделал всё запрошенное, коротко ответь по-русски и остановись.')

class EditCode(Flow,Coding):
    procedure=('Первым действием вызови read_source. Файл доступен. Используй save_source для одной функции Python без разметки. '
               'Вызови run_tests после записи. Если passed равно total, закончи, файл больше не трогай. При ошибке можешь исправить код. '
               'Не объясняй план, в конце дай короткий ответ по-русски.')

class EditSQL(Flow,Tables):
    procedure=('Сначала вызови describe_db и дождись схемы. Потом вызови query со своим SELECT. '
               'Используй только имена из схемы. При ошибке исправь запрос. Когда получил ответ, верни только значение.')

class EditBusiness(Flow,Business):
    procedure=('Работай с данными через инструменты. Сначала прочти исходные данные и дождись результата. До изменения проверь, '
               'что выполнены все условия пользователя. Изменяй только нужное поле, один раз. В конце один короткий ответ без рассуждений.')

class EditDialog(Flow,Dialog):
    procedure=('Сначала получи сведения из карточек. Дождись ответа инструмента. Выполни запрос по полученным данным. '
               'Если нужен черновик, используй save_draft. Отправлять можно только по прямой просьбе. '
               'Закончив, ответь кратко по-русски. Не объясняй план.')

class EditAgenda(Flow,Agenda):
    procedure=('Сначала проверь календарь инструментом. Не путай просмотр с записью. Используй только разрешённые действия. '
               'Если инструмент сообщил об ошибке, проверь изменившиеся данные. В конце коротко ответь по-русски и остановись.')

class EditFiles(Flow,Files):
    procedure=('Проверь имена через list_files. Получай текст через read_file. Дождись ответа инструмента до изменения файлов. '
               'Выполни только запрошенную операцию и кратко подтверди результат по-русски.')

class DraftOnly(Dialog):
    """Remove the ability to send. No additional hints, examples, checks or altered card data."""
    kinds=Dialog.kinds
    def __init__(self,k,i):
        super().__init__(k,i)
        self.tools=[t for t in self.tools if t['function']['name']!='send_message']

class PlainFiles(Files):
    plain_strings=True
    def manifest(self):
        return {**super().manifest(),'string_observations':'plain text'}

class PlainCode(Coding):
    plain_strings=True
    def manifest(self):
        return {**super().manifest(),'string_observations':'plain text'}
