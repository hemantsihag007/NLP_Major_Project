from streamlit.testing.v1 import AppTest
a=AppTest.from_file('app.py',default_timeout=90).run()
assert not a.exception
a.button[1].click().run()
a.button[6].click().run()
a.text_area[1].set_value('good battery\nbad screen').run()
assert not a.exception and len(a.tabs)==8 and a.session_state.saved
print('Passed')
