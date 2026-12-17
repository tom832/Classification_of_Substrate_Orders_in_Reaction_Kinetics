import os
import json
#Remove tensorflow loading messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  # or any {'0', '1', '2'}
#Use only CPU
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"

import argparse
import matplotlib.pylab as plt

from utils import predict_from_file, generate_predicted_grouping, grouping_index_to_names, model_columns, plot_kinetics_mech

from tensorflow.keras.models import load_model

import os
# Native terminal output; no Windows-only shell command.


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('filename', help = 'data file; should be a txt with TAB delimitations')
    parser.add_argument('--model', default='Data/M1_20_model_S_noXS_01to5.h5',
                        help='Trained HDF5 model (default: %(default)s)')
    parser.add_argument('--S0', type=float, help='Initial concentration of starting material for product-only data')
    parser.add_argument('--columns', nargs='+', help='Column names per sample for custom models, e.g. Time S catT')
    parser.add_argument('--plot', choices=('true', 'false'), type=str.lower, default='true',
                        help='Plot the normalized data (default: true)')
    parser.add_argument('--plot_name', type=str)
    args = parser.parse_args()

    data_file = args.filename
    plot = args.plot == 'true'
    plot_name = args.plot_name
    model_file = args.model
    model_name = os.path.basename(model_file)
    S0 = args.S0
    try:
        model = load_model(model_file, compile=False)
    except Exception as exc:
        parser.error(f'Could not load {model_file}: {exc}')

    columns = model_columns.get(model_name, args.columns)
    if not columns:
        parser.error('Provide --columns for a model with an unknown filename.')

    predictions, original_data, samples = predict_from_file(model, data_file, columns = columns, A0 = S0)
    if plot_name:
        os.makedirs('all_data_output', exist_ok=True)
        os.makedirs('all_data_plot', exist_ok=True)
        with open(f'all_data_output/{plot_name}.json', 'w') as f:
            json.dump(predictions.tolist(), f, indent=2)
    else:
        with open('pred.json', 'w') as f:
            json.dump(predictions.tolist(), f, indent=2)
    grouping = generate_predicted_grouping(predictions)
    grouping.sort()
    grouping_names = grouping_index_to_names(grouping)


    if len(grouping_names) == 1:
        print('Kinetic data is consistent with mechanism\033[1m',grouping_names[0], "\033[0m")
    else:
        print('Kinetic data is consistent with mechanisms\033[1m', *grouping_names, "\033[0m", sep = ' ')

    if plot:
        print('Plotting results')
        try:
            plot_kinetics_mech(original_data[0], grouping_names, columns = samples, A0 = original_data[1], save_name=plot_name)
            plt.show()
        except:
            print('There was an error when plotting. Double-check that Images folder is included in the folder in which you are running this script.')

if __name__ == '__main__':
    # try:
    main()
    # except:
    #     print('\nThere was an ERROR running this prediction. Double-check: \n-that you have selected the right trained model for the shape of your data, and provided the correct path to the model file.')
