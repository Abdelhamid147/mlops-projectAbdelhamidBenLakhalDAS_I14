import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(description="Machine Learning Pipeline")

    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--load", action="store_true")

    args = parser.parse_args()

    if args.prepare:
        x_train, x_test, y_train, y_test = prepare_data()

    elif args.train:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)

    elif args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    elif args.save:
        print("Use --train to train and save a model.")

    elif args.load:
        load_model()

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
