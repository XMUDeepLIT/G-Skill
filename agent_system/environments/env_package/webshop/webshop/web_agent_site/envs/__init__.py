from gym.envs.registration import register

register(
  id='WebAgentSiteEnv-v0',
  entry_point='web_agent_site.envs.web_agent_site_env:WebAgentSiteEnv',
)

register(
  id='WebAgentTextEnv-v0',
  entry_point='web_agent_site.envs.web_agent_text_env:WebAgentTextEnv',
)

# Keep the text environment available through the package-level API used by
# the Ray worker and the upstream WebShop examples.  Importing only the text
# implementation preserves lazy loading of the Selenium-backed site env.
from .web_agent_text_env import WebAgentTextEnv

__all__ = ['WebAgentTextEnv']
