from option import parse_args
from trainer import SRTrainer

def main():
    cfg = parse_args()
    print(cfg)
    trainer = SRTrainer(cfg)
    trainer.train()

if __name__ == '__main__':
    main()