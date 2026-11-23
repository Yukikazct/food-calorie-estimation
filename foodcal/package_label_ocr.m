#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
int main(int argc, const char *argv[]) {
    if (argc != 2) return 2;
    @autoreleasepool {
        NSURL *photo = [NSURL fileURLWithPath:@(argv[1])];
        VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] init];
        request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
        NSArray<NSString *> *supported = [request supportedRecognitionLanguagesAndReturnError:nil];
        NSMutableArray<NSString *> *languages = [NSMutableArray array];
        for (NSString *code in @[@"zh-Hans", @"zh-Hant", @"en-US"]) {
            if ([supported containsObject:code]) [languages addObject:code];
        }
        if (languages.count) request.recognitionLanguages = languages;
        request.usesLanguageCorrection = NO;
        request.minimumTextHeight = .007;

        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithURL:photo options:@{}];
        if (![handler performRequests:@[request] error:nil]) return 1;
        NSMutableArray *lines = [NSMutableArray array];
        for (VNRecognizedTextObservation *observation in request.results) {
            VNRecognizedText *candidate = [observation topCandidates:1].firstObject;
            if (!candidate) continue;
            CGRect box = observation.boundingBox;
            [lines addObject:@{@"text": candidate.string, @"confidence": @(candidate.confidence),
                @"box": @[@(CGRectGetMinX(box)), @(1 - CGRectGetMaxY(box)),
                          @(CGRectGetMaxX(box)), @(1 - CGRectGetMinY(box))]}];
        }
        NSData *data = [NSJSONSerialization dataWithJSONObject:lines options:0 error:nil];
        if (!data) return 1;
        [[NSFileHandle fileHandleWithStandardOutput] writeData:data];
    }
    return 0;
}
