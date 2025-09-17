import asyncio
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

class TestAgent(Agent):
    async def setup(self):
        print(f"Agent {self.jid} démarré avec succès sur Openfire.")
        # Ajout d'un comportement pour tester la réception de messages
        self.add_behaviour(self.TestBehaviour())

    class TestBehaviour(CyclicBehaviour):
        async def run(self):
            msg = await self.receive(timeout=10)  # Attendre un message pendant 10 secondes
            if msg:
                print(f"Message reçu : {msg.body}")
            else:
                print("Aucun message reçu.")

    async def join(self):
        pass


async def main():
    # Remplacez par le JID et mot de passe de "arielo" créés dans Openfire
    agent = TestAgent("arielo@localhost", "1234")
    await agent.start()
    print("Appuyez sur Ctrl+C pour arrêter l'agent...")
    await agent.join()  # Garde l'agent en vie jusqu'à interruption

if __name__ == "__main__":
    asyncio.run(main())