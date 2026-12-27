"""Post-hoc instruction changes for known failure modes. No initial data, schemas, or answers change."""
from customers import Customer
from browser_lab import Browser

class CustomerGuide(Customer):
    def system_for(self,mode):
        assert mode=='flow'
        return ('Ты оператор. Говори с клиентом на русском. Все сообщения клиенту передавай через reply. '
                'Первый вызов reply вернёт сообщение клиента в поле customer. Прочитай его. Продолжай этот же диалог. '
                'Делай только то, что клиент разрешил. Результат сообщи клиенту вторым вызовом reply. '
                'После закрытия диалога коротко подведи итог для оператора на русском.')

class BrowserGuide(Browser):
    def system_for(self,mode):
        assert mode=='flow'
        return ('Открой страницу через view. Работай с видимыми элементами по их id. '
                'Сверяй результат по изменившейся странице. Если видишь отказ, действие не выполнено. '
                'Для исправления нужно снова применить инструменты. Объявляй успех только после подтверждения со страницы. '
                'Строго соблюдай требуемый формат ответа. Не добавляй пояснений.')
