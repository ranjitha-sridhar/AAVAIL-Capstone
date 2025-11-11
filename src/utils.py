import logging

def setup_logger(log_file='logs/app.log'):
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger()

def log_prediction(prediction, model_version='v1'):
    logger = setup_logger()
    logger.info(f'Model Version: {model_version}, Prediction: {prediction}')
