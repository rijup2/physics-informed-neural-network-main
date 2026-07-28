from src.training.pn_junction_trainer import PNJunctionTrainer

trainer = PNJunctionTrainer()

loss, training_time = trainer.train(
    epochs=2000,
    lr=0.0001,
    batch_size=32
)

print(loss)
print(training_time)