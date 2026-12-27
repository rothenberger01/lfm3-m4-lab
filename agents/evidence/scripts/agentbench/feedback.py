"""Matched error feedback trial. No solver or test oracle is called by an action."""
from shared import *
from calendar_lab import Agenda
from dialog import Dialog
from space import Space

class RecheckAgenda(Agenda):
    def call(self,n,a):
        try:
            return super().call(n,a)
        except Reject as ex:
            if n=='book':
                # All remaining slots, in original order. No ranking or selection.
                options=super().call('availability',{})
                raise Reject(str(ex)+' Свободные слоты сейчас: '+compact(options))
            raise

class RecheckSpace(Space):
    def call(self,n,a):
        if n=='inspect_scene':
            self.looked=True
        else:
            require(getattr(self,'looked',False),'Редактор требует получить текущую сцену через inspect_scene перед первым изменением.')
        return super().call(n,a)

class RecheckDialog(Dialog):
    def call(self,n,a):
        if n=='read_card':
            reply=super().call(n,a)
            self.opened_card=reply['номер']
            return reply
        if n in ('save_draft','send_message'):
            require(getattr(self,'opened_card',None)==a['number'],'Нужно открыть карточку через read_card до записи текста.')
        return super().call(n,a)
